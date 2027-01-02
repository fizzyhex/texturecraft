use super::brush_compiles::StrokePipelines;
use super::brush_geometry::{self, BrushGeometry, Covers, GeometryWarmup, Rays};
use super::smudge::GpuSmudge;
use super::{
    Arc, BrushInput, EyeDepth, GpuBrushStroke, GpuStencil, ImageRes, Mat4, Parameters, SpareAlpha, TILE, Tiles, Visibility, Weak, clear_tiles, extent,
    gpu_stencil, texture,
};
use crate::gpu_alpha::AlphaGenerator;
use texturecraft_paint::alphas::{LibraryAlpha, LibraryAlphaParams};

pub(crate) struct BrushPipeline {
    pub(super) rays: Option<Rays>,
    pub(super) depth: Option<(Weak<EyeDepth>, wgpu::TextureView)>,
    pub(super) stencil_image: Option<(Weak<ImageRes>, wgpu::TextureView)>,
    /// The library alpha generated on the GPU: its id, settings and side, and its texture
    pub(super) library_tip: Option<((String, LibraryAlphaParams, u32), wgpu::TextureView)>,
    pub(super) image_tip: Option<(Weak<ImageRes>, wgpu::TextureView)>,
    pub(super) blank_tip: wgpu::TextureView,
    pub(super) projection_readback: Option<wgpu::ComputePipeline>,
    pub(super) spare_alpha: SpareAlpha,
    /// The surfaces sharing UVs with each texel's owner, for the last G-buffer that has them
    pub(super) covers: Option<Covers>,
    /// The rays and covers a worker prepares for the shown set
    pub(super) warming: Option<GeometryWarmup>,
    /// Bound when the set has no shared surfaces
    pub(super) no_covers: SurfaceCovers,
}

mod surface_covers;
pub(super) use surface_covers::SurfaceCovers;

impl BrushPipeline {
    pub(crate) fn clear_visibility(&mut self) {
        self.rays = None;
        self.depth = None;
        self.stencil_image = None;
        self.covers = None;
        self.warming = None;
    }

    /// Have a worker prepare what strokes on `geometry` will read, where it is not kept yet
    pub(crate) fn warm_geometry(&mut self, gpu: (&wgpu::Device, &wgpu::Queue), workers: &Arc<crate::compile_queue::CompileQueue>, geometry: &BrushGeometry) {
        self.take_warmed();
        if self.warming.as_ref().is_some_and(|warming| warming.prepares(geometry)) {
            return;
        }

        // What replaced meshes and resolutions left goes now, not with the next stroke
        self.warming = None;
        self.rays.take_if(|(bvh, ..)| bvh.strong_count() == 0);
        self.covers.take_if(|(uv, _)| uv.strong_count() == 0);

        let needs_rays = self.rays.as_ref().is_none_or(|(bvh, ..)| !bvh.ptr_eq(&Arc::downgrade(&geometry.bvh)));
        let needs_covers = geometry.uv.shared_surfaces && self.covers.as_ref().is_none_or(|(uv, _)| !uv.ptr_eq(&Arc::downgrade(&geometry.uv)));
        if needs_rays || needs_covers {
            match GeometryWarmup::start(gpu, workers, geometry, (needs_rays, needs_covers)) {
                Ok(warming) => self.warming = Some(warming),
                Err(error) => log::debug!("the first stroke prepares the brush geometry, its worker could not start: {error}"),
            }
        }
    }

    /// Keep what the worker made for the next strokes, if it is done. After an error the stroke tries again itself.
    pub(crate) fn take_warmed(&mut self) {
        let Some(prepared) = self.warming.as_mut().and_then(GeometryWarmup::take) else { return };
        self.warming = None;
        match prepared {
            Ok(prepared) => {
                self.rays = prepared.rays.or(self.rays.take());
                self.covers = prepared.covers.or(self.covers.take());
            }
            Err(error) => log::debug!("the first stroke prepares the brush geometry: {error}"),
        }
    }

    /// Whether the worker is done and nothing took what it made
    pub(crate) fn has_warmed(&self) -> bool {
        self.warming.as_ref().is_some_and(GeometryWarmup::finished)
    }

    /// GPU memory of the rays and covers kept for the next strokes
    pub(crate) fn geometry_bytes(&self) -> u64 {
        let rays = self.rays.as_ref().map_or(0, |(_, nodes, triangles)| nodes.size() + triangles.size());
        let covers = self.covers.as_ref().map_or(0, |(_, covers)| {
            let first = covers.first.texture();
            u64::from(first.width()) * u64::from(first.height()) * 4 + covers.entries.size()
        });
        rays + covers
    }

    pub fn new(device: &wgpu::Device) -> Self {
        let blank_tip = texture(device, [1, 1], wgpu::TextureFormat::R32Float).create_view(&Default::default());
        let no_covers = SurfaceCovers {
            first: texture(device, [1, 1], wgpu::TextureFormat::R32Uint).create_view(&Default::default()),
            entries: super::storage(device, "tc_brush_no_covers", &[0_u32; 3]),
        };
        Self {
            rays: None,
            depth: None,
            stencil_image: None,
            library_tip: None,
            image_tip: None,
            blank_tip,
            projection_readback: None,
            spare_alpha: SpareAlpha::default(),
            covers: None,
            warming: None,
            no_covers,
        }
    }

    /// Drop the generated library tip and every input the start cached: the surface covers, the
    /// mesh (BVH) buffers, the depth, the projection image, the uploaded image tip and the spare
    /// alpha the failed stroke left behind. A failed start may have left them invalid, so the
    /// retry allocates them again
    pub(crate) fn forget_failed_start(&mut self) {
        self.library_tip = None;
        self.image_tip = None;
        if let Ok(mut spare) = self.spare_alpha.lock() {
            *spare = None;
        }
        self.clear_visibility();
    }

    /// Tests: whether the mesh (BVH) buffers are kept for the next stroke
    #[cfg(test)]
    pub(crate) fn has_rays(&self) -> bool {
        self.rays.is_some()
    }

    /// Tests: whether a worker still prepares rays or covers
    #[cfg(test)]
    pub(crate) fn is_warming(&self) -> bool {
        self.warming.is_some()
    }

    /// Tests: the kept nodes and cover entries, to tell whether a stroke made new ones
    #[cfg(test)]
    pub(crate) fn kept_geometry(&self) -> Option<(wgpu::Buffer, wgpu::Buffer)> {
        Some((self.rays.as_ref()?.1.clone(), self.covers.as_ref()?.1.entries.clone()))
    }

    /// Tests: whether surface covers are kept for a G-buffer
    #[cfg(test)]
    pub(crate) fn has_covers(&self) -> bool {
        self.covers.is_some()
    }

    /// Tests: the side of the library alpha the last brush generated
    #[cfg(test)]
    pub(crate) fn library_tip_side(&self) -> Option<u32> {
        self.library_tip.as_ref().map(|((_, _, side), _)| *side)
    }

    /// The library alpha `alpha` with `params`, generated on the GPU at `side` texels with its
    /// mip chain (kept until another alpha, setting or side is asked for). A GPU error is
    /// returned and nothing is kept, so the brush's memory retry generates it again.
    fn library_tip(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        alpha: &LibraryAlpha,
        params: &LibraryAlphaParams,
        side: u32,
        generator: &AlphaGenerator,
    ) -> Result<wgpu::TextureView, String> {
        let key = (alpha.id.clone(), alpha.sanitized_parameters(params), side);
        if let Some((previous, view)) = &self.library_tip
            && *previous == key
        {
            return Ok(view.clone());
        }

        self.library_tip = None;
        let texture = crate::gpu_trace::scoped(device, "library brush alpha", || generator.generate(device, queue, &alpha.gpu_spec(params), side))?;
        let view = texture.create_view(&Default::default());
        self.library_tip = Some((key, view.clone()));
        Ok(view)
    }

    fn brush_tip(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &BrushInput,
        generator: Option<&AlphaGenerator>,
    ) -> Result<wgpu::TextureView, String> {
        if let Some(image) = &input.alpha_image {
            let key = Arc::downgrade(image);
            if let Some((previous, view)) = &self.image_tip
                && previous.ptr_eq(&key)
            {
                return Ok(view.clone());
            }

            let view = gpu_stencil::upload_image(device, queue, image).map_err(|_| "The brush alpha exceeds the adapter's texture layout limits.")?;
            self.image_tip = Some((key, view.clone()));
            return Ok(view);
        }

        // Match full-size brush texel density within the device limit while preserving CPU tip detail
        if let Some(alpha) = input.settings.library_alpha() {
            let side = library_tip_side(input.settings.size, (input.uv.width, input.uv.height), device.limits().max_texture_dimension_2d);
            let generator = generator.ok_or("The GPU library brush tip pipelines are unavailable.")?;
            return self.library_tip(device, queue, alpha, &input.settings.alpha_library_params, side, generator);
        }

        self.library_tip = None;

        Ok(self.blank_tip.clone())
    }

    /// The surfaces sharing each texel's UVs with its owner (none when the set has no shared
    /// surfaces), kept for the G-buffer until another one asks
    fn surface_covers(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, input: &BrushInput) -> Result<SurfaceCovers, String> {
        if !input.uv.shared_surfaces {
            return Ok(self.no_covers.clone());
        }

        let key = Arc::downgrade(&input.uv);
        if let Some((previous, covers)) = &self.covers
            && previous.ptr_eq(&key)
        {
            return Ok(covers.clone());
        }

        self.covers = None;
        let covers = brush_geometry::covers(device, queue, &input.mesh, input.material, &input.uv)?;
        Ok(self.covers.insert(covers).1.clone())
    }

    pub(super) fn visibility(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, input: &BrushInput) -> Result<Visibility, String> {
        let key = Arc::downgrade(&input.bvh);
        if self.rays.as_ref().is_none_or(|(last, ..)| !last.ptr_eq(&key)) {
            self.rays = Some(brush_geometry::rays(device, &input.bvh)?);
        }
        let (_, nodes, triangles) = self.rays.as_ref().ok_or("brush meshes are missing")?;
        let depth = if let Some(depth) = &input.depth {
            let key = Arc::downgrade(depth);
            if self.depth.as_ref().is_none_or(|(last, _)| !last.ptr_eq(&key)) {
                let surface = texture(device, [depth.width, depth.height], wgpu::TextureFormat::R32Float);
                queue.write_texture(
                    surface.as_image_copy(),
                    bytemuck::cast_slice(&depth.dist),
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(depth.width * 4), rows_per_image: None },
                    extent(depth.width, depth.height),
                );
                self.depth = Some((key, surface.create_view(&Default::default())));
            }
            self.depth.as_ref().ok_or("brush depth is missing")?.1.clone()
        } else {
            texture(device, [1, 1], wgpu::TextureFormat::R32Float).create_view(&Default::default())
        };
        Ok(Visibility { nodes: nodes.clone(), triangles: triangles.clone(), depth })
    }

    /// `smudge_maps`: a smudge source the compositor already wrote (`smudge_source`)
    pub fn begin(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: BrushInput,
        (surface, coverage): ((wgpu::TextureView, wgpu::Buffer), Option<wgpu::Buffer>),
        mut source_maps: Option<super::smudge::SourceMaps>,
        (pipeline, smudge_pipelines, library_tip): StrokePipelines,
    ) -> Result<GpuBrushStroke, String> {
        let size = [input.uv.width, input.uv.height];
        if size.into_iter().any(|edge| !edge.is_multiple_of(TILE) || edge > device.limits().max_texture_dimension_2d) {
            return Err("unsupported GPU brush texture size".into());
        }

        if input.limit.as_ref().is_some_and(|(mask, _)| [mask.width(), mask.height()] != size || mask.comps() != 1) {
            return Err("The quick mask does not match the GPU brush texture size.".into());
        }

        let clone_coverage = input.clone.as_ref().and_then(|clone| clone.coverage.as_ref());
        if clone_coverage.is_some_and(|coverage| [coverage.width(), coverage.height()] != size || coverage.comps() != 1) {
            return Err("The clone source does not match the GPU brush texture size.".into());
        }

        let uv_coverage_only = coverage.is_some();
        let visibility = if uv_coverage_only {
            Visibility {
                nodes: surface.1.clone(),
                triangles: surface.1.clone(),
                depth: texture(device, [1, 1], wgpu::TextureFormat::R32Float).create_view(&Default::default()),
            }
        } else {
            // What the worker has not finished, this stroke prepares itself
            self.take_warmed();
            self.warming = None;
            self.visibility(device, queue, &input)?
        };
        let spare = self.spare_alpha.lock().ok().and_then(|mut spare| spare.take());
        let alpha = match spare {
            Some((alpha, written)) if [alpha.width(), alpha.height()] == size => {
                clear_tiles(queue, &alpha, &written);
                alpha
            }
            _ => texture(device, size, wgpu::TextureFormat::R16Uint),
        };
        let view = alpha.create_view(&Default::default());
        let (lo, hi) = input.mesh.bounds();
        let center = (lo + hi) * 0.5;
        let radius = (hi - lo).length().mul_add(0.5, 0.0).max(1e-4);
        self.stencil_image.take_if(|(source, _)| source.strong_count() == 0);
        self.image_tip.take_if(|(source, _)| source.strong_count() == 0);
        let projection = if let Some(stencil) = &input.stencil {
            let key = Arc::downgrade(&stencil.image);
            if self.stencil_image.as_ref().is_none_or(|(previous, _)| !previous.ptr_eq(&key)) {
                self.stencil_image = None;
                self.stencil_image = Some((key, gpu_stencil::upload_image(device, queue, &stencil.image)?));
            }
            let (_, image) = self.stencil_image.as_ref().ok_or("projection image missing")?;
            let stencil = GpuStencil::new(device, image.clone(), stencil, center, radius);
            let readback = self.projection_readback.get_or_insert_with(|| gpu_stencil::readback_pipeline(device)).clone();
            Some((stencil, readback))
        } else {
            None
        };
        let settings = &input.settings;
        let tip = self.brush_tip(device, queue, &input, library_tip.as_deref())?;
        let covers = match coverage {
            Some(entries) => SurfaceCovers { first: self.no_covers.first.clone(), entries },
            None => self.surface_covers(device, queue, &input)?,
        };
        let smudge = match &input.smudge {
            Some(source) => {
                let pipelines = smudge_pipelines.ok_or("The GPU smudge pipelines are unavailable.")?;
                Some(GpuSmudge::new(device, queue, pipelines, size, source, source_maps.take())?)
            }
            None => None,
        };
        let clone_source = match &input.clone {
            Some(clone) => Some(super::clone_source::GpuClone::new(device, queue, size, clone, source_maps.take())?),
            None => None,
        };
        let (sin, cos) = settings.alpha_params.rotation.to_radians().sin_cos();
        let mut params = Parameters {
            camera: Mat4::IDENTITY.to_cols_array_2d(),
            eye: [0.0; 4],
            view_scale: [0.0, settings.angle_fade.1.to_radians().cos(), settings.angle_fade.0.to_radians().cos(), 0.0],
            mesh: center.extend(radius).to_array(),
            ortho: [0.0; 4],
            shape: [settings.alpha_params.size_x, settings.alpha_params.size_y, settings.alpha_params.roundness, settings.alpha_params.contrast],
            alpha_rotation: [sin, cos],
            surface_size: size,
            flags: [
                0,
                u32::from(settings.backface_culling),
                u32::from(settings.alpha_params.invert),
                input.limit.as_ref().map_or(0, |(_, invert)| 1 + u32::from(*invert)),
            ],
            stamp_blending: settings.stamp_blending as u32,
            clone_offset: input.clone.as_ref().map_or([0; 2], |clone| clone_offset(clone.offset, size)),
            clone_mode: input.clone.as_ref().map_or(0, |clone| if clone.coverage.is_some() { 2 } else { 1 }),
        };
        if let Some(depth) = &input.depth {
            params.camera = depth.view_proj.to_cols_array_2d();
            params.eye = depth.eye.extend(depth.bias).to_array();
            params.view_scale[0] = (depth.height as f32 * depth.view_proj.row(1).truncate().length()).max(f32::EPSILON);
            params.view_scale[3] = 1.0;
            if let Some(to_eye) = depth.orthographic_to_eye {
                params.ortho = to_eye.extend(1.0).to_array();
            }
        }
        Ok(GpuBrushStroke {
            input,
            pipeline,
            device: device.clone(),
            queue: queue.clone(),
            surface,
            visibility,
            alpha,
            view,
            tip,
            params,
            scratch: None,
            #[cfg(test)]
            failing_scratch_allocations: 0,
            projection,
            uv_coverage_only,
            covers,
            written: Tiles::new(),
            spare_alpha: self.spare_alpha.clone(),
            smudge,
            clone_source,
            release_inputs: None,
        })
    }
}

/// A clone offset in texels as the shader adds it: one beyond the set reads nothing either way
pub(super) fn clone_offset(offset: [i64; 2], size: [u32; 2]) -> [i32; 2] {
    std::array::from_fn(|axis| {
        let side = i64::from(size[axis]);
        i32::try_from(offset[axis].clamp(-side, side)).unwrap_or(0)
    })
}

/// The side of a library tip for a brush of `size` (radius as a fraction of the mesh diagonal) on
/// a set of `set` texels: the stamp's diameter in set texels as a power of two, at least the CPU
/// image's side, at most `max_side`
pub(super) fn library_tip_side(size: f32, set: (u32, u32), max_side: u32) -> u32 {
    let diameter = (2.0 * size.max(0.0) * set.0.max(set.1) as f32).ceil().min(u32::MAX as f32) as u32;
    diameter.max(texturecraft_paint::alphas::BASE as u32).checked_next_power_of_two().unwrap_or(u32::MAX).min(max_side.max(1))
}
