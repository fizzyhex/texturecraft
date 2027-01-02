//! What a stroke in the 3D view reads of the mesh and its UVs: the ray tree behind the camera's visibility and the
//! surfaces sharing each texel. Both take long on a large set, so a worker prepares them once the set is shown.

use rayon::slice::ParallelSliceMut;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{
    Arc, Mutex, PoisonError, Weak,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use texturecraft_geom::{Bvh, Mesh, UvGBuffer};

use super::brush_pipeline::SurfaceCovers;
use super::{extent, storage, texture};
use crate::compile_queue::{CompileQueue, Priority};

/// Marks a texel's last covering triangle
const LAST_COVER: u32 = 1 << 31;

/// A texture set's mesh and UVs as the strokes painting it read them
#[derive(Clone)]
pub struct BrushGeometry {
    pub mesh: Arc<Mesh>,
    pub bvh: Arc<Bvh>,
    pub uv: Arc<UvGBuffer>,
    pub material: usize,
}

impl BrushGeometry {
    /// About what its buffers take: a few shared surfaces more or less do not matter
    pub(crate) fn estimated_bytes(&self) -> u64 {
        let (node_rows, triangle_rows) = crate::gpu_trace::bvh_row_counts(&self.bvh);
        let covers = if self.uv.shared_surfaces { self.uv.tri.len() as u64 * 4 } else { 0 };
        (node_rows as u64 + triangle_rows as u64) * size_of::<[u32; 4]>() as u64 + covers
    }
}

/// The ray tree's nodes and triangles, for the tree they were made from
pub(super) type Rays = (Weak<Bvh>, wgpu::Buffer, wgpu::Buffer);
/// The covers, for the G-buffer they were made from
pub(super) type Covers = (Weak<UvGBuffer>, SurfaceCovers);

pub(super) fn rays(device: &wgpu::Device, bvh: &Arc<Bvh>) -> Result<Rays, String> {
    let (node_rows, triangle_rows) = crate::gpu_trace::bvh_row_counts(bvh);
    let bytes = (node_rows.max(triangle_rows) as u64).saturating_mul(size_of::<[u32; 4]>() as u64);
    if bytes > device.limits().max_storage_buffer_binding_size.min(device.limits().max_buffer_size) {
        return Err("mesh visibility buffers exceed this adapter's limits".into());
    }

    let (mut nodes, mut triangles) = (Vec::new(), Vec::new());
    crate::gpu_trace::append_bvh_rows(bvh, &mut nodes, &mut triangles, |_| ([0; 3], [0; 4]));
    Ok((Arc::downgrade(bvh), storage(device, "tc_brush_nodes", &nodes), storage(device, "tc_brush_triangles", &triangles)))
}

/// The surfaces sharing each texel's UVs with its owner
pub(super) fn covers(device: &wgpu::Device, queue: &wgpu::Queue, mesh: &Mesh, material: usize, uv: &Arc<UvGBuffer>) -> Result<Covers, String> {
    let limits = device.limits();
    let buffer_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    let entry_bytes = size_of::<[u32; 3]>() as u64;
    let storage_entries = buffer_bytes / entry_bytes;
    let refusal = || "The surfaces sharing UVs exceed this adapter's buffer limits.".to_owned();
    if storage_entries == 0 {
        return Err(refusal());
    }

    let max_entries = storage_entries.min(u64::from(LAST_COVER / 3 - 1)) as usize;
    let mut covers = texturecraft_paint::non_owner_covers(mesh, material, uv, max_entries).ok_or_else(refusal)?;
    covers.par_sort_unstable_by_key(|&(texel, triangle, _)| (texel, triangle));

    let (width, height) = (uv.width, uv.height);
    let mut first = vec![0_u32; width as usize * height as usize];
    let mut entries = Vec::with_capacity(covers.len().max(1) * 3);
    for (index, &(texel, triangle, [second, third])) in covers.iter().enumerate() {
        if first[texel] == 0 {
            first[texel] = index as u32 + 1;
        }

        let last = covers.get(index + 1).is_none_or(|next| next.0 != texel);
        entries.extend([triangle | if last { LAST_COVER } else { 0 }, second.to_bits(), third.to_bits()]);
    }
    if entries.is_empty() {
        entries.extend([0; 3]);
    }

    let first_texture = texture(device, [width, height], wgpu::TextureFormat::R32Uint);
    queue.write_texture(
        first_texture.as_image_copy(),
        bytemuck::cast_slice(&first),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * 4), rows_per_image: None },
        extent(width, height),
    );
    let covers = SurfaceCovers { first: first_texture.create_view(&Default::default()), entries: storage(device, "tc_brush_covers", &entries) };
    Ok((Arc::downgrade(uv), covers))
}

pub(super) struct Prepared {
    pub(super) rays: Option<Rays>,
    pub(super) covers: Option<Covers>,
}

/// A worker preparing what strokes will read
pub(super) struct GeometryWarmup {
    bvh: Weak<Bvh>,
    uv: Weak<UvGBuffer>,
    finished: Arc<AtomicBool>,
    result: Mutex<mpsc::Receiver<Result<Prepared, String>>>,
}

impl GeometryWarmup {
    /// Prepare the parts `geometry` needs (`rays`, `covers`) behind the compiles waiting for a worker
    pub(super) fn start(
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        workers: &Arc<CompileQueue>,
        geometry: &BrushGeometry,
        (needs_rays, needs_covers): (bool, bool),
    ) -> std::io::Result<Self> {
        let (bvh, uv, mesh) = (Arc::downgrade(&geometry.bvh), Arc::downgrade(&geometry.uv), Arc::downgrade(&geometry.mesh));
        let material = geometry.material;
        let finished = Arc::new(AtomicBool::new(false));
        let (send, result) = mpsc::sync_channel(1);
        let warmup = Self { bvh: bvh.clone(), uv: uv.clone(), finished: finished.clone(), result: Mutex::new(result) };

        let (device, queue) = (device.clone(), queue.clone());
        let prepare = move || {
            // A mesh, set or resolution replaced while this waited needs nothing any more
            let (Some(bvh), Some(uv), Some(mesh)) = (bvh.upgrade(), uv.upgrade(), mesh.upgrade()) else {
                return Ok(Prepared { rays: None, covers: None });
            };
            crate::gpu_trace::scoped(&device, "GPU brush geometry", || {
                let rays = needs_rays.then(|| rays(&device, &bvh)).transpose()?;
                let covers = needs_covers.then(|| covers(&device, &queue, &mesh, material, &uv)).transpose()?;
                Ok(Prepared { rays, covers })
            })?
        };
        workers.submit(Priority::Background, move || {
            let prepared = catch_unwind(AssertUnwindSafe(prepare)).unwrap_or_else(|_| Err("the brush geometry worker stopped unexpectedly".into()));
            let _ = send.send(prepared);
            finished.store(true, Ordering::Release);
        })?;
        Ok(warmup)
    }

    pub(super) fn prepares(&self, geometry: &BrushGeometry) -> bool {
        self.bvh.ptr_eq(&Arc::downgrade(&geometry.bvh)) && self.uv.ptr_eq(&Arc::downgrade(&geometry.uv))
    }

    pub(super) fn finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }

    /// What the worker made, once it is done
    pub(super) fn take(&mut self) -> Option<Result<Prepared, String>> {
        match self.result.get_mut().unwrap_or_else(PoisonError::into_inner).try_recv() {
            Ok(prepared) => Some(prepared),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => Some(Err("the brush geometry worker stopped unexpectedly".into())),
        }
    }
}
