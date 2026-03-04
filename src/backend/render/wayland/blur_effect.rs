use std::{
    borrow::{Borrow, BorrowMut},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicPtr, Ordering},
    },
};

use cgmath::{Matrix3, Vector2};
use smithay::{
    backend::{
        allocator::Fourcc,
        renderer::{
            Bind, BlitFrame, Color32F, ContextId, Frame, FrameContext, ImportAll, Offscreen,
            Renderer, Texture, TextureFilter,
            element::{Element, Id, Kind, RenderElement},
            gles::{
                GlesError, GlesFrame, GlesRenderer, GlesTexProgram, GlesTexture, Uniform,
                UniformName, UniformType, UniformValue, ffi,
            },
            sync::SyncPoint,
            utils::{CommitCounter, DamageSet},
        },
    },
    utils::{
        Buffer, Logical, Physical, Point, Rectangle, Scale, Size, Transform, user_data::UserDataMap,
    },
    wayland::compositor::SurfaceData,
};

use crate::{
    backend::render::{element::AsGlowRenderer, wayland::clipped_surface::ClippingShader},
    wayland::handlers::background_effect::ComputedBlurRegionCachedState,
};

pub static BLUR_DOWNSAMPLE_SHADER: &str = include_str!("../shaders/blur_downsample.frag");
pub static BLUR_UPSAMPLE_SHADER: &str = include_str!("../shaders/blur_upsample.frag");

const PASSES: usize = 3;
const OFFSET: f64 = 1.1;
const NOISE: f32 = 0.03;

#[derive(Debug, Clone)]
pub struct BlurShaders {
    down: GlesTexProgram,
    up: GlesTexProgram,
}

impl BlurShaders {
    pub fn compile(renderer: &mut GlesRenderer) -> Result<BlurShaders, GlesError> {
        let up = renderer.compile_custom_texture_shader(
            BLUR_UPSAMPLE_SHADER,
            &[
                UniformName::new("half_pixel", UniformType::_2f),
                UniformName::new("offset", UniformType::_1f),
            ],
        )?;
        let down = renderer.compile_custom_texture_shader(
            BLUR_DOWNSAMPLE_SHADER,
            &[
                UniformName::new("half_pixel", UniformType::_2f),
                UniformName::new("offset", UniformType::_1f),
            ],
        )?;

        Ok(BlurShaders { up, down })
    }

    pub fn get<R: AsGlowRenderer>(renderer: &R) -> Self {
        Borrow::<GlesRenderer>::borrow(renderer.glow_renderer())
            .egl_context()
            .user_data()
            .get::<BlurShaders>()
            .expect("Custom Shaders not initialized")
            .clone()
    }
}

type BlurTexture = Arc<Mutex<Option<GlesTexture>>>;
type WeakTexture = Weak<Mutex<Option<GlesTexture>>>;
struct WeakTextureRef(AtomicPtr<Mutex<Option<GlesTexture>>>);
impl WeakTextureRef {
    pub fn new() -> Self {
        Self(AtomicPtr::new(
            Weak::<Mutex<Option<GlesTexture>>>::new().into_raw() as *mut _,
        ))
    }

    pub fn get(&self) -> WeakTexture {
        let ptr = self.0.load(Ordering::Acquire);
        let weak = unsafe { Weak::from_raw(ptr) };
        let res = weak.clone();
        let _ = weak.into_raw();
        res
    }

    pub fn set(&self, tex: &BlurTexture) {
        let ptr = Arc::downgrade(tex).into_raw() as *mut _;
        let old = self.0.swap(ptr, Ordering::AcqRel);
        let _ = unsafe { Weak::from_raw(old) };
    }
}
impl Clone for WeakTextureRef {
    fn clone(&self) -> Self {
        WeakTextureRef(AtomicPtr::new(Weak::into_raw(self.get()) as *mut _))
    }
}

struct BlurState {
    id: Id,
    renderer_id: Option<ContextId<GlesTexture>>,
    texture: WeakTextureRef,
    src: Size<f64, Buffer>,
    offset: f64,
    passes: usize,
    region: Vec<Rectangle<i32, Logical>>,
}

unsafe impl Send for BlurState {}
unsafe impl Sync for BlurState {}

impl BlurState {
    fn new() -> Self {
        BlurState {
            id: Id::new(),
            renderer_id: None,
            texture: WeakTextureRef::new(),
            src: Size::new(0., 0.),
            offset: 0.,
            passes: 0,
            region: Vec::new(),
        }
    }
}

pub struct BlurElement {
    id: Id,
    src: Size<f64, Buffer>,
    geometry: Rectangle<f64, Logical>,
    scaling_shaders: BlurShaders,
    render_shader: GlesTexProgram,
    dirty: bool,
    texture: WeakTextureRef,
    region: Vec<Rectangle<i32, Physical>>,
    offset: f64,
    passes: usize,
    uniforms: Vec<Uniform<'static>>,
}

impl BlurElement {
    pub fn from_surface<R: ImportAll + AsGlowRenderer>(
        renderer: &mut R,
        states: &SurfaceData,
        geometry: Rectangle<f64, Logical>,
        output_scale: f64,
        radii: [u8; 4],
    ) -> Result<Option<Self>, R::Error> {
        let mut blur_region_state = states.cached_state.get::<ComputedBlurRegionCachedState>();
        let Some(region) = blur_region_state.current().blur_region.as_ref() else {
            return Ok(None);
        };

        let mut extended_geometry = geometry;
        let radius = OFFSET * 2.0f64.powf(PASSES as f64);
        extended_geometry.loc -= Point::new(radius, radius);
        extended_geometry.size += Size::new(radius, radius).upscale(2.);

        // compute input_to_geo so that it crops the extended capture radius
        let geo_scale = {
            let Scale { x, y } = extended_geometry.size.to_f64() / geometry.size.to_f64();
            Matrix3::from_nonuniform_scale(x as f32, y as f32)
        };
        let geo_translation = {
            let offset = (extended_geometry.loc - geometry.loc).to_f64();
            Matrix3::from_translation(Vector2::new(
                (offset.x / geometry.size.w as f64) as f32,
                (offset.y / geometry.size.h as f64) as f32,
            ))
        };
        let input_to_geo = geo_scale * geo_translation;

        let uniforms = vec![
            Uniform::new("geo_size", (geometry.size.w as f32, geometry.size.h as f32)),
            Uniform::new(
                "corner_radius",
                [
                    radii[3] as f32,
                    radii[1] as f32,
                    radii[0] as f32,
                    radii[2] as f32,
                ],
            ),
            Uniform::new(
                "input_to_geo",
                UniformValue::Matrix3x3 {
                    matrices: vec![*AsRef::<[f32; 9]>::as_ref(&input_to_geo)],
                    transpose: false,
                },
            ),
            Uniform::new("noise", UniformValue::_1f(NOISE)),
        ];

        let state = states
            .data_map
            .get_or_insert_threadsafe::<Mutex<BlurState>, _>(|| Mutex::new(BlurState::new()));

        Ok(Some(Self::from_state(
            renderer,
            extended_geometry,
            &region,
            output_scale,
            &mut *state.lock().unwrap(),
            uniforms,
        )?))
    }

    fn from_state<R: AsGlowRenderer>(
        renderer: &mut R,
        geometry: Rectangle<f64, Logical>,
        region: &Vec<Rectangle<i32, Logical>>,
        output_scale: f64,
        state: &mut BlurState,
        uniforms: Vec<Uniform<'static>>,
    ) -> Result<Self, R::Error> {
        let renderer_id = renderer.glow_renderer().context_id();
        let src = geometry.size.to_buffer(output_scale, Transform::Normal);

        let dirty = !(state
            .renderer_id
            .as_ref()
            .is_some_and(|id| id == &renderer_id)
            && state
                .texture
                .get()
                .upgrade()
                .is_some_and(|tex| tex.lock().unwrap().is_some())
            && &state.region == region
            && state.src == src);
        state.renderer_id = Some(renderer_id);
        state.offset = OFFSET * output_scale; // we want the blur result to be stable across scaling;
        state.passes = PASSES;
        state.region = region.clone();
        state.src = src;

        Ok(BlurElement {
            id: state.id.clone(),
            src,
            geometry,
            scaling_shaders: BlurShaders::get(renderer),
            render_shader: ClippingShader::get(renderer),
            dirty,
            texture: state.texture.clone(),
            offset: state.offset,
            passes: state.passes,
            region: region
                .iter()
                .map(|rect| rect.to_physical_precise_round(output_scale))
                .collect(),
            uniforms,
        })
    }
}

impl Element for BlurElement {
    fn id(&self) -> &Id {
        &self.id
    }

    fn current_commit(&self) -> CommitCounter {
        Default::default()
    }

    fn src(&self) -> Rectangle<f64, Buffer> {
        Rectangle::from_size(self.src)
    }

    fn geometry(&self, scale: Scale<f64>) -> Rectangle<i32, Physical> {
        self.geometry.to_physical_precise_round(scale)
    }

    fn transform(&self) -> Transform {
        Transform::Normal
    }

    fn damage_since(
        &self,
        scale: Scale<f64>,
        commit: Option<CommitCounter>,
    ) -> DamageSet<i32, Physical> {
        if commit.is_none() || self.dirty {
            DamageSet::from_slice(&[self.geometry.to_physical_precise_round(scale)])
        } else {
            DamageSet::default()
        }
    }

    fn alpha(&self) -> f32 {
        1.0
    }

    fn kind(&self) -> Kind {
        Kind::default()
    }

    fn is_framebuffer_effect(&self) -> bool {
        true
    }
}

impl<R: Renderer + AsGlowRenderer> RenderElement<R> for BlurElement {
    fn capture_framebuffer(
        &self,
        frame: &mut <R>::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        cache: &UserDataMap,
    ) -> Result<(), <R>::Error> {
        let glow_frame = <R as AsGlowRenderer>::glow_frame_mut(frame);
        let gles_frame = BorrowMut::<GlesFrame<'_, '_>>::borrow_mut(glow_frame);
        let transform = gles_frame.transformation();
        let tex_size = self.src.to_i32_round();

        let texture_ref = cache.get_or_insert_threadsafe(BlurTexture::default);
        let mut texture_entry = texture_ref.lock().unwrap();
        if self.dirty {
            texture_entry.take();
        }

        let mut renderer = gles_frame.renderer();
        if texture_entry.is_none() {
            *texture_entry = Some(
                renderer
                    .as_mut()
                    .create_buffer(Fourcc::Abgr8888, tex_size)
                    .map_err(R::from_gles_error)?,
            );
        }
        let texture = texture_entry.as_mut().unwrap();
        self.texture.set(&texture_ref);
        let mut off_texture = renderer
            .as_mut()
            .create_buffer(Fourcc::Abgr8888, tex_size)
            .map_err(R::from_gles_error)?;
        std::mem::drop(renderer);

        let sync = blit_from_active_fb(gles_frame, src, dst, transform, texture)
            .map_err(R::from_gles_error)?;
        gles_frame.wait(&sync).map_err(R::from_gles_error)?;

        let mut textures = [texture, &mut off_texture];
        render_blur(
            gles_frame.renderer().as_mut(),
            &self.scaling_shaders,
            &mut textures,
            self.offset,
            self.passes,
        )
        .map_err(R::from_gles_error)?;

        Ok(())
    }

    fn draw(
        &self,
        frame: &mut R::Frame<'_, '_>,
        src: Rectangle<f64, Buffer>,
        dst: Rectangle<i32, Physical>,
        damage: &[Rectangle<i32, Physical>],
        opaque_regions: &[Rectangle<i32, Physical>],
    ) -> Result<(), R::Error> {
        let glow_frame = <R as AsGlowRenderer>::glow_frame_mut(frame);
        let damage = self
            .region
            .iter()
            .flat_map(|rect| damage.iter().flat_map(|r| r.intersection(*rect)))
            .collect::<Vec<_>>();
        let texture = self
            .texture
            .get()
            .upgrade()
            .ok_or(R::from_gles_error(GlesError::BlitError))?;
        let texture_ref = texture.lock().unwrap();

        BorrowMut::<GlesFrame<'_, '_>>::borrow_mut(glow_frame)
            .render_texture_from_to(
                texture_ref
                    .as_ref()
                    .ok_or(R::from_gles_error(GlesError::BlitError))?,
                src,
                dst,
                &damage,
                opaque_regions,
                Transform::Normal,
                1.0,
                Some(&self.render_shader),
                &self.uniforms,
            )
            .map_err(R::from_gles_error)
    }
}

fn blit_from_active_fb(
    frame: &mut GlesFrame<'_, '_>,
    src: Rectangle<f64, Buffer>,
    dst: Rectangle<i32, Physical>,
    transform: Transform,
    to_texture: &mut GlesTexture,
) -> Result<SyncPoint, GlesError> {
    if transform != Transform::Normal {
        let tex_size = to_texture
            .size()
            .to_logical(1, Transform::Normal)
            .to_physical(1);
        let mut renderer = frame.renderer();
        let mut tmp_texture = renderer.as_mut().create_buffer(
            Fourcc::Abgr8888,
            dst.size.to_logical(1).to_buffer(1, Transform::Normal),
        )?;
        let mut fb_tmp = renderer.as_mut().bind(&mut tmp_texture)?;
        let mut fb = renderer.as_mut().bind(to_texture)?;
        std::mem::drop(renderer);

        frame.blit_to(
            &mut fb_tmp,
            dst,
            Rectangle::from_size(dst.size),
            TextureFilter::Linear,
        )?;
        std::mem::drop(fb_tmp);

        let mut renderer = frame.renderer();
        let mut frame = renderer
            .as_mut()
            .render(&mut fb, tex_size, Transform::Normal)?;
        Frame::render_texture_from_to(
            &mut frame,
            &tmp_texture,
            Rectangle::from_size(
                dst.size
                    .to_logical(1)
                    .to_buffer(1, Transform::Normal)
                    .to_f64(),
            ),
            src.to_logical(1., Transform::Normal, &src.size)
                .to_physical(1.)
                .to_i32_round(),
            &[Rectangle::from_size(dst.size)],
            &[Rectangle::from_size(dst.size)],
            transform,
            1.0,
        )?;
        std::mem::drop(tmp_texture);
        frame.finish()
    } else {
        let mut fb = frame.renderer().as_mut().bind(to_texture)?;

        frame
            .blit_to(
                &mut fb,
                dst,
                src.to_logical(1., Transform::Normal, &src.size)
                    .to_physical(1.)
                    .to_i32_round(),
                TextureFilter::Linear,
            )
            .map(|_| SyncPoint::signaled())
    }
}

fn render_blur(
    renderer: &mut GlesRenderer,
    shaders: &BlurShaders,
    textures: &mut [&mut GlesTexture; 2],
    offset: f64,
    passes: usize,
) -> Result<(), GlesError> {
    for i in 0..passes {
        let tex_size = textures[0].size();
        let [src_tex, target_tex] = textures;
        let mut fb = renderer.bind(*target_tex)?;

        let adjusted_tex_size = tex_size.downscale(1 << i);
        let target_tex_size = tex_size
            .downscale(1 << i + 1)
            .to_logical(1, Transform::Normal)
            .to_physical(1);
        let half_pixel = [
            1.0 / (adjusted_tex_size.w as f32 / 2.0),
            1.0 / (adjusted_tex_size.h as f32 / 2.0),
        ];

        let mut frame = renderer.render(
            &mut fb,
            tex_size.to_logical(1, Transform::Normal).to_physical(1),
            Transform::Normal,
        )?;
        frame.clear(
            Color32F::new(0., 0., 0., 0.),
            &[Rectangle::from_size(
                tex_size.to_logical(1, Transform::Normal).to_physical(1),
            )],
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_S,
                ffi::CLAMP_TO_EDGE as i32,
            );
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_T,
                ffi::CLAMP_TO_EDGE as i32,
            );
        })?;
        frame.render_texture_from_to(
            src_tex,
            Rectangle::from_size(adjusted_tex_size.to_f64()),
            Rectangle::from_size(target_tex_size),
            &[Rectangle::from_size(target_tex_size)],
            &[Rectangle::from_size(target_tex_size)],
            Transform::Normal,
            1.0,
            Some(&shaders.down),
            &[
                Uniform::new("half_pixel", half_pixel),
                Uniform::new("offset", (offset / (1 << i) as f64) as f32),
            ],
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::REPEAT as i32);
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::REPEAT as i32);
        })?;
        let sync = frame.finish()?;
        std::mem::drop(fb);
        renderer.wait(&sync)?;

        textures.swap(0, 1);
    }

    for i in 0..passes {
        let tex_size = textures[0].size();
        let [src_tex, target_tex] = textures;
        let mut fb = renderer.bind(*target_tex)?;

        let adjusted_tex_size = tex_size.downscale(1 << (passes - i));
        let target_tex_size = tex_size
            .downscale(1 << (passes - i - 1))
            .to_logical(1, Transform::Normal)
            .to_physical(1);
        let half_pixel = [
            1.0 / (adjusted_tex_size.w as f32 / 2.0),
            1.0 / (adjusted_tex_size.h as f32 / 2.0),
        ];

        let mut frame = renderer.render(
            &mut fb,
            tex_size.to_logical(1, Transform::Normal).to_physical(1),
            Transform::Normal,
        )?;
        frame.clear(
            Color32F::new(0., 0., 0., 0.),
            &[Rectangle::from_size(
                tex_size.to_logical(1, Transform::Normal).to_physical(1),
            )],
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_S,
                ffi::CLAMP_TO_EDGE as i32,
            );
            gl.TexParameteri(
                ffi::TEXTURE_2D,
                ffi::TEXTURE_WRAP_T,
                ffi::CLAMP_TO_EDGE as i32,
            );
        })?;
        frame.render_texture_from_to(
            src_tex,
            Rectangle::from_size(adjusted_tex_size.to_f64()),
            Rectangle::from_size(target_tex_size),
            &[Rectangle::from_size(target_tex_size)],
            &[Rectangle::from_size(target_tex_size)],
            Transform::Normal,
            1.0,
            Some(&shaders.up),
            &[
                Uniform::new("half_pixel", half_pixel),
                Uniform::new("offset", (offset / (1 << (passes - i)) as f64) as f32),
            ],
        )?;
        frame.with_context(|gl| unsafe {
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_S, ffi::REPEAT as i32);
            gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_WRAP_T, ffi::REPEAT as i32);
        })?;
        let sync = frame.finish()?;
        std::mem::drop(fb);
        renderer.wait(&sync)?;

        textures.swap(0, 1);
    }

    // textures always end up the right way around with `self.texture` containing our final render,
    // since we render PASSES * 2 (downscale and upscale), so the number of swaps is always even.
    Ok(())
}
