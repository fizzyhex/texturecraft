use super::uploads::Uploads;
use super::{
    Arc, AtlasIdentity, AtlasMips, ColorImage, ColorPart, ImageRegion, ImageRes, RawPlane, RgbaLevel, RgbaRegion, Weak, arrange_images, atlas_texture,
};

use crate::gpu_memory::upload_budget::UploadBudget;

pub(crate) struct TileImageAtlas {
    pub(super) images: Vec<AtlasIdentity>,
    pub(super) regions: Vec<ImageRegion>,
    pub(super) color: Vec<RgbaRegion>,
    pub(super) color_mips: Vec<AtlasMips>,
    pub(super) raw: Vec<(Weak<Vec<f32>>, ImageRegion)>,
    /// Projector planes in a composite share its surface mesh
    projector_mesh: Option<Weak<texturecraft_geom::Mesh>>,
    pub(crate) view: wgpu::TextureView,
    /// Bytes of its texture, counted against the memory budget
    pub(crate) bytes: u64,
}

impl TileImageAtlas {
    pub(crate) fn matches(&self, gray: &[&Arc<ImageRes>], color: &[(ColorImage<'_>, AtlasMips)], raw: &[RawPlane]) -> bool {
        self.regions.len() == gray.len()
            && self.color.len() == color.len()
            && self
                .images
                .iter()
                .zip(gray.iter().map(|&image| ColorImage::Authored(image)).chain(color.iter().map(|&(image, _)| image)))
                .all(|(old, new)| old.matches(new))
            && self.color_mips.iter().eq(color.iter().map(|(_, mips)| mips))
            && self.holds_raw(raw)
    }

    pub(crate) fn is_live(&self) -> bool {
        self.projector_mesh.as_ref().is_none_or(|mesh| mesh.strong_count() != 0)
            && self.images.iter().all(AtlasIdentity::is_live)
            && self.raw.iter().all(|(texels, _)| texels.strong_count() != 0)
    }

    pub(crate) fn empty_view(device: &wgpu::Device) -> wgpu::TextureView {
        atlas_texture(device, 1, 1, 2).create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
    }

    pub(crate) fn append_rgba(&self, words: &mut Vec<u32>, color_index: usize, srgb: bool) -> u32 {
        let region = &self.color[color_index];
        let offset = words.len() as u32;
        let [width, height] = region.planes[0].size;

        // Bit 9: halved levels follow the planes; without levels the words are exactly as before
        let flags = region.encoding as u32 | (u32::from(srgb) << 8) | (u32::from(!region.levels.is_empty()) << 9);
        words.extend([width, height, flags]);
        for plane in &region.planes {
            words.extend(plane.origin);
        }

        // The level count, each level's word offset (so a level is one read away), then per level its width, height, encoding and plane origins
        if !region.levels.is_empty() {
            words.push(region.levels.len() as u32);
            let table = words.len();
            words.resize(table + region.levels.len(), 0);
            for (index, level) in region.levels.iter().enumerate() {
                words[table + index] = words.len() as u32;
                words.extend([level.size[0], level.size[1], level.encoding as u32]);
                for plane in &level.planes {
                    words.extend(plane.origin);
                }
            }
        }
        offset
    }

    /// The words of raw plane `index`: width, height and its origin (x, y, layer), read as f32 bits.
    pub(crate) fn append_raw(&self, words: &mut Vec<u32>, index: usize) -> u32 {
        let offset = words.len() as u32;
        let (_, region) = &self.raw[index];
        words.extend([region.size[0], region.size[1]]);
        words.extend(region.origin);
        offset
    }

    /// The atlas of these images: `held` with only the images that changed uploaded again where the rest of its layout
    /// stays (an edit cooks one graph of many again), else a new one. A failure gives `held` up too, as it may be half
    /// written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn refresh(
        held: Option<Self>,
        gpu: (&wgpu::Device, &wgpu::Queue),
        gray: &[&Arc<ImageRes>],
        color: &[(ColorImage<'_>, AtlasMips)],
        raw: &[RawPlane],
        depth: Option<&crate::gpu_image_source::GpuProjectorDepth>,
        budget: Option<&UploadBudget>,
        preview: bool,
    ) -> Result<Self, String> {
        if let Some(mut atlas) = held
            && atlas.replace_images(gpu, gray, color, raw, budget, preview)?
        {
            return Ok(atlas);
        }
        Self::new(gpu, gray, color, raw, depth, budget, preview)
    }

    /// Upload the images that differ from the held ones into their places. False, with nothing written, when the images
    /// would be laid out otherwise or a raw plane changed.
    fn replace_images(
        &mut self,
        gpu: (&wgpu::Device, &wgpu::Queue),
        gray: &[&Arc<ImageRes>],
        color: &[(ColorImage<'_>, AtlasMips)],
        raw: &[RawPlane],
        budget: Option<&UploadBudget>,
        preview: bool,
    ) -> Result<bool, String> {
        if self.regions.len() != gray.len() || self.color.len() != color.len() || !self.holds_raw(raw) {
            return Ok(false);
        }

        let (held_gray, held_color) = self.images.split_at(gray.len());
        let changed_gray: Vec<_> = (0..gray.len()).filter(|&index| !held_gray[index].matches(ColorImage::Authored(gray[index]))).collect();
        if changed_gray.iter().any(|&index| self.regions[index].size != [gray[index].width.max(1), gray[index].height.max(1)]) {
            return Ok(false);
        }

        let mut changed_color = Vec::new();
        for (index, &(image, mips)) in color.iter().enumerate() {
            if held_color[index].matches(image) && self.color_mips[index] == mips {
                continue;
            }

            let parts = image.parts(mips, budget)?;
            if !self.color[index].holds(&parts) {
                return Ok(false);
            }
            changed_color.push((index, parts));
        }

        let mut uploads = Uploads { gpu, texture: self.view.texture(), budget, preview, pixels: Vec::new(), pending: 0 };
        for &index in &changed_gray {
            uploads.gray(gray[index], &self.regions[index])?;
        }
        for (index, parts) in &changed_color {
            for (&(texels, _, encoding), planes) in parts.iter().zip(self.color[*index].parts_planes()) {
                uploads.color(texels, encoding, planes)?;
            }
        }
        for index in changed_gray {
            self.images[index] = AtlasIdentity::of(ColorImage::Authored(gray[index]));
        }
        for (index, _) in changed_color {
            let (image, mips) = color[index];
            self.images[gray.len() + index] = AtlasIdentity::of(image);
            self.color_mips[index] = mips;
        }
        Ok(true)
    }

    fn holds_raw(&self, raw: &[RawPlane]) -> bool {
        self.raw.len() == raw.len() && self.raw.iter().zip(raw).all(|((old, region), new)| old.ptr_eq(&Arc::downgrade(&new.texels)) && region.size == new.size)
    }

    /// Upload `gray` (one plane each), `color` (one to four planes each by encoding, plus the
    /// chosen halved levels) and `raw` (one exact-f32 plane each, `depth` rasterizing the planes
    /// the GPU writes) into one array texture. A `preview` compositor's upload waits for its
    /// earlier bands without holding the device.
    pub(crate) fn new(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        gray: &[&Arc<ImageRes>],
        color: &[(ColorImage<'_>, AtlasMips)],
        raw: &[RawPlane],
        depth: Option<&crate::gpu_image_source::GpuProjectorDepth>,
        budget: Option<&UploadBudget>,
        preview: bool,
    ) -> Result<Self, String> {
        let limits = device.limits();
        let size = |image: &Arc<ImageRes>| [image.width.max(1), image.height.max(1)];

        // Per colour image: the image, then each level, with its encoding
        let color_parts: Vec<Vec<ColorPart>> = color.iter().map(|&(image, mips)| image.parts(mips, budget)).collect::<Result<_, _>>()?;
        let sizes: Vec<_> = gray
            .iter()
            .map(|image| size(image))
            .chain(color_parts.iter().flatten().flat_map(|&(_, size, encoding)| std::iter::repeat_n(size, encoding.planes())))
            .chain(raw.iter().map(|plane| plane.size.map(|side| side.max(1))))
            .collect();
        let (extent, regions) = arrange_images(&sizes, limits.max_texture_dimension_2d, limits.max_texture_array_layers, device.adapter_info().backend)?;
        let bytes = extent.into_iter().map(u64::from).product::<u64>() * size_of::<u32>() as u64;
        if let Some(budget) = budget {
            budget.reserve(bytes)?;
        }
        let texture = atlas_texture(device, extent[0], extent[1], extent[2]);
        let mut uploads = Uploads { gpu: (device, queue), texture: &texture, budget, preview, pixels: Vec::new(), pending: 0 };
        let (gray_regions, mut remaining) = regions.split_at(gray.len());
        for (image, region) in gray.iter().zip(gray_regions) {
            uploads.gray(image, region)?;
        }
        let mut color_layout = Vec::new();
        for parts in &color_parts {
            let mut uploaded = Vec::new();
            for &(texels, size, encoding) in parts {
                let (planes, rest) = remaining.split_at(encoding.planes());
                remaining = rest;
                uploads.color(texels, encoding, planes)?;
                uploaded.push(RgbaLevel { size, encoding, planes: planes.to_vec() });
            }
            let mut uploaded = uploaded.into_iter();
            let Some(image) = uploaded.next() else { continue };
            color_layout.push(RgbaRegion { encoding: image.encoding, planes: image.planes, levels: uploaded.collect() });
        }
        let mut raw_layout = Vec::new();
        for (plane, region) in raw.iter().zip(remaining) {
            match &plane.raster {
                Some(grid) => {
                    if let Some(budget) = budget {
                        budget.check()?;
                    }
                    let depth = depth.ok_or("The GPU projector depth passes are missing.")?;
                    let job = grid.pack()?;
                    if let Some(budget) = budget {
                        budget.reserve(bytes.saturating_add(job.gpu_bytes()))?;
                    }
                    depth.raster_into((device, queue), &job, &texture, region.origin)?;
                    if let Some(budget) = budget {
                        crate::gpu_memory::upload_budget::settle(device, queue)?;
                        budget.reserve(bytes)?;
                    }
                }
                None => uploads.write(region, &mut |top, rows, width, words| {
                    let first = top as usize * width as usize;
                    let end = first + rows as usize * width as usize;
                    words.extend((first..end).map(|index| plane.texels.get(index).copied().unwrap_or_default().to_bits()));
                })?,
            }
            raw_layout.push((Arc::downgrade(&plane.texels), *region));
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        Ok(Self {
            images: gray.iter().map(|&image| ColorImage::Authored(image)).chain(color.iter().map(|&(image, _)| image)).map(AtlasIdentity::of).collect(),
            regions: gray_regions.to_vec(),
            color: color_layout,
            color_mips: color.iter().map(|&(_, mips)| mips).collect(),
            raw: raw_layout,
            projector_mesh: raw.iter().find_map(|plane| plane.raster.as_ref()).map(|grid| grid.mesh.clone()),
            view,
            bytes,
        })
    }
}
