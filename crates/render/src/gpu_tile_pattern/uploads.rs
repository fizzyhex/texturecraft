use super::{Arc, IMAGE_ROWS, ImageRegion, ImageRes, PartTexels, RgbaEncoding};

use crate::gpu_memory::upload_budget::{UploadBudget, begin_band};

/// Appends the words of a first row, a row count and the width
type PackRows<'a> = &'a mut dyn FnMut(u32, u32, u32, &mut Vec<u32>);

/// Writes images into their places in an atlas texture, in bands of rows
pub(super) struct Uploads<'a> {
    pub(super) gpu: (&'a wgpu::Device, &'a wgpu::Queue),
    pub(super) texture: &'a wgpu::Texture,
    pub(super) budget: Option<&'a UploadBudget>,
    pub(super) preview: bool,
    pub(super) pixels: Vec<u32>,
    /// Staged bytes not yet retired
    pub(super) pending: u64,
}

impl Uploads<'_> {
    /// Write `region`, whose words `pack` appends for a first row, a row count and the width
    pub(super) fn write(&mut self, region: &ImageRegion, pack: PackRows<'_>) -> Result<(), String> {
        let (device, queue) = self.gpu;
        let [width, height] = region.size;
        for top in (0..height).step_by(IMAGE_ROWS) {
            let rows = (height - top).min(IMAGE_ROWS as u32);
            let bytes = u64::from(width) * u64::from(rows) * 4;
            begin_band(device, queue, self.budget, &mut self.pending, bytes, self.preview)?;
            self.pixels.clear();
            pack(top, rows, width, &mut self.pixels);
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    origin: wgpu::Origin3d { x: region.origin[0], y: region.origin[1] + top, z: region.origin[2] },
                    ..self.texture.as_image_copy()
                },
                bytemuck::cast_slice(&self.pixels),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
                wgpu::Extent3d { width, height: rows, depth_or_array_layers: 1 },
            );
        }
        Ok(())
    }

    pub(super) fn gray(&mut self, image: &Arc<ImageRes>, region: &ImageRegion) -> Result<(), String> {
        self.write(region, &mut |top, rows, width, words| {
            let first = top as usize * width as usize;
            let end = first + rows as usize * width as usize;
            words.extend((first..end).map(|index| {
                let [r, g, b, _] = image.rgba.get(index).copied().unwrap_or_default();
                ((r + g + b) / 3.0).to_bits()
            }));
        })
    }

    pub(super) fn color(&mut self, texels: PartTexels<'_>, encoding: RgbaEncoding, planes: &[ImageRegion]) -> Result<(), String> {
        for (lane, plane) in planes.iter().enumerate() {
            self.write(plane, &mut |top, rows, width, words| texels.pack_rows(encoding, lane, top, rows, width, words))?;
        }
        Ok(())
    }
}
