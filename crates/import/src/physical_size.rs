//! Fills sized physically: the tiling that lays a material on the UVs at the size its package declares.
//!
//! A fill whose UV transform has `scaleMode` 1 repeats its material
//! `radius · unit / (rate · declared size)` times across the texture, about the texture's centre:
//! - `radius`: the mesh's normalisation radius, in units of the mesh file;
//! - `unit`: centimetres per unit of the mesh file, kept in the reserved bytes of the stored scene's header
//!   ([`centimetres_per_unit`]);
//! - `rate`: UV length per normalised length on the set's mesh ([`uv_rate`]);
//! - declared size: `physicalSize` of the package's graph, in centimetres ([`declared_size`]). The fill's own
//!   `scalePhysicalSize` is not read (it stayed 10 × 10 where the declared 30 and 60 fitted).
//!
//! Measured on two projects: a material of 60 cm on a mesh in centimetres repeats 2.1545 ± 0.0003 times (the rule: 2.1547),
//! one of 30 cm on a mesh in metres 1.57789 ± 0.00004 times (the rule: 1.57793).
//! `scaleMode` 2 lays the plain tiling (`scaleFactors`), whatever `scalePhysicalSize` says: measured on one tyre
//! whose tread correlates 0.996 with the original so.

use texturecraft_geom::Mesh;
use texturecraft_geom::glam::Vec3;
use texturecraft_import_reader::model::{FillEffect, ProjectSource};

use crate::graph_library::GraphLibrary;

/// File-format data: where the reference app keeps the mesh file's unit in the stored scene's 512-byte header (the first
/// four of the 64 reserved bytes, a little-endian `f32`). Files of scene version 1.7 have it: 1, 2.54, 30.48 or 100 on
/// every sample, and the unit scale of the mesh file itself wherever that was at hand. Older files hold filler there.
const UNIT_OFFSET: usize = 448;
/// Units taken as real, in centimetres: from a micrometre to a kilometre (the filler reads as a large negative number).
const UNIT_RANGE: std::ops::RangeInclusive<f32> = 1e-4..=1e5;

/// Centimetres per unit of the mesh file, from the stored scene; `None` where the file does not say.
pub fn centimetres_per_unit(scene: &[u8]) -> Option<f32> {
    let bytes = scene.get(UNIT_OFFSET..)?.first_chunk::<4>()?;
    Some(f32::from_le_bytes(*bytes)).filter(|unit| UNIT_RANGE.contains(unit))
}

/// The UV length per length on the mesh of material `slot`: the mean over every triangle's three edges. An edge without
/// length counts as 0. Within 0.006 % of the figure the reference app stores for a set, on all four sets compared.
pub fn uv_rate(mesh: &Mesh, slot: usize) -> Option<f32> {
    let (mut sum, mut edges) = (0.0f64, 0u64);
    for part in mesh.submeshes.iter().filter(|part| part.material == slot) {
        let indices = mesh.indices.get(part.start as usize..).unwrap_or_default();
        for triangle in indices.get(..part.count as usize).unwrap_or(indices).as_chunks::<3>().0 {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (triangle[a] as usize, triangle[b] as usize);
                let (Some(p), Some(q)) = (mesh.positions.get(a), mesh.positions.get(b)) else { continue };
                let (Some(s), Some(t)) = (mesh.uvs.get(a), mesh.uvs.get(b)) else { continue };
                let length = Vec3::distance(*p, *q);
                if length > 0.0 {
                    sum += f64::from(s.distance(*t) / length);
                }
                edges += 1;
            }
        }
    }
    let rate = (sum / edges.max(1) as f64) as f32;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

/// Centimetres on the mesh that one texture width covers for a set of `rate`, normalised by `radius`.
pub fn uv_length(radius: f32, unit: f32, rate: f32) -> Option<f32> {
    let length = radius * unit / rate;
    (length.is_finite() && length > 0.0).then_some(length)
}

/// The width and height in centimetres that a package's description (`xml`) declares for its graph `pkg_url`.
pub fn declared_size(xml: &[u8], pkg_url: &str) -> Option<[f32; 2]> {
    let text = std::str::from_utf8(xml).ok()?;
    let url = format!("pkgurl=\"{pkg_url}\"");
    let tag = text.split("<graph ").skip(1).map(opening_tag).find(|tag| tag.contains(&url))?;
    let value = tag.split(" physicalSize=\"").nth(1)?.split('"').next()?;
    let mut sides = value.split(',').map(|side| side.trim().parse::<f32>().ok().filter(|side| side.is_finite() && *side > 0.0));
    Some([sides.next()??, sides.next()??])
}

/// `rest` up to the `>` that ends its tag, one inside a quoted value aside.
fn opening_tag(rest: &str) -> &str {
    let mut quoted = false;
    let end = rest.find(|c| {
        quoted ^= c == '"';
        c == '>' && !quoted
    });
    end.and_then(|end| rest.get(..end)).unwrap_or(rest)
}

/// The repetitions of a physically sized `fill` over a texture `uv_length` centimetres wide; `None` where a size is
/// missing or its graphs declare different ones.
pub fn repeats(fill: &FillEffect, uv_length: Option<f32>, graphs: Option<&GraphLibrary>) -> Option<[f32; 2]> {
    let (uv_length, graphs) = (uv_length?, graphs?);
    let mut sizes = fill.sources.iter().filter(|source| !matches!(source, ProjectSource::Uniform(_))).map(|source| match source {
        ProjectSource::Procedural(p) => p.procedural.as_ref().and_then(|p| graphs.of(p)?.declared_size),
        _ => None,
    });
    let size = sizes.next()??;
    sizes.all(|other| other == Some(size)).then(|| size.map(|side| uv_length / side))
}

#[cfg(test)]
mod tests {
    use super::*;
    use texturecraft_geom::SubMesh;
    use texturecraft_geom::glam::Vec2;

    #[test]
    fn the_unit_is_read_from_the_scene_header_and_filler_is_none() {
        let mut scene = vec![0xcd; 512];
        assert_eq!(centimetres_per_unit(&scene), None, "filler of older files");

        scene[UNIT_OFFSET..UNIT_OFFSET + 4].copy_from_slice(&2.54f32.to_le_bytes());

        assert_eq!(centimetres_per_unit(&scene), Some(2.54));
        assert_eq!(centimetres_per_unit(&scene[..UNIT_OFFSET + 2]), None);
    }

    #[test]
    fn the_rate_is_the_mean_over_all_edges_of_the_slot() {
        // a 3-4-5 triangle at UV rates 1/3, 1/4 and √2/5, then one collapsed to a point (three edges counted as 0)
        let mesh = Mesh {
            positions: vec![Vec3::ZERO, Vec3::X * 3.0, Vec3::Y * 4.0, Vec3::ONE],
            uvs: vec![Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE],
            indices: vec![0, 1, 2, 3, 3, 3],
            submeshes: vec![SubMesh { name: "part".into(), material: 1, start: 0, count: 6 }],
            ..Mesh::default()
        };

        let rate = uv_rate(&mesh, 1).unwrap();

        let want = (1.0 / 3.0 + 1.0 / 4.0 + 2f32.sqrt() / 5.0) / 6.0;
        assert!((rate - want).abs() < 1e-6, "{rate} vs {want}");
        assert_eq!(uv_rate(&mesh, 0), None, "no triangle of that slot");
    }

    #[test]
    fn a_package_declares_each_graphs_size() {
        let xml =
            br#"<graphs><graph pkgurl="pkg://helper" label="H"></graph><graph pkgurl="pkg://wood" label="W > H" physicalSize="60,30,2"></graph></graphs>"#;

        assert_eq!(declared_size(xml, "pkg://wood"), Some([60.0, 30.0]));
        assert_eq!(declared_size(xml, "pkg://helper"), None);
        assert_eq!(declared_size(br#"<graph pkgurl="pkg://g" physicalSize="0,0,0">"#, "pkg://g"), None, "0: not declared");
    }
}
