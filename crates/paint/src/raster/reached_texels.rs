//! Which of a triangle's texels a stamp can reach, so that a small stamp on a large triangle does not visit them all.

use std::ops::Range;

use texturecraft_geom::glam::{DVec2, DVec3, Vec3};

use super::{GATHERED, Reach};
use crate::stroke::Stamp;

/// Texels kept around those in reach, for a position that rounds into it.
const MARGIN: f64 = 1.0;

/// The reach's share added for rounding, of its own length and of the coordinates' size.
const ROUNDING: f64 = 1e-4;

/// A thinner triangle than this (the squared sine between its steps along the texture's axes) is scanned whole.
const MIN_TURN: f64 = 1e-9;

/// The radius around the stamp's centre no texel it paints lies beyond; `None` for a stamp whose axes are not at right
/// angles and of length 1, which says nothing about it.
fn farthest(stamp: &Stamp, reach: Reach) -> Option<f64> {
    let [x, y, z] = [stamp.tangent, stamp.bitangent, stamp.normal].map(|v| v.as_dvec3());
    let square = [x.dot(x) - 1.0, y.dot(y) - 1.0, z.dot(z) - 1.0, x.dot(y), y.dot(z), z.dot(x)].into_iter().all(|off| off.abs() < 1e-3);
    // across the plane every reach ends at √2 radii; off it at the stamp's depth, or one radius past the slack
    let (flat, height) = match reach {
        Reach::Plane => (2.0, f64::from(stamp.depth)),
        Reach::Round { .. } | Reach::Fading { .. } => (2.0, f64::from(GATHERED)),
    };
    let radii = match reach {
        // the height is the way along the eye's ray to where the texel reads the tip
        Reach::Fading { .. } => f64::sqrt(flat) + height,
        _ => (flat + height * height).sqrt(),
    };
    let farthest = f64::from(stamp.radius) * radii;
    (square && farthest.is_finite()).then_some(farthest)
}

/// The texels of a triangle a stamp can paint, row by row, and some around them.
pub(super) struct ReachedTexels {
    pub(super) rows: Range<u32>,
    columns: Range<u32>,
    /// The triangle in the texture, in texels; `None` for one whose rows are scanned whole.
    triangle: Option<[DVec2; 3]>,
    sphere: Option<Ellipse>,
}

/// Where the sphere a stamp reaches cuts the triangle's plane, in texels: `xx·x² + 2·xy·x·y + yy·y² ≤ left` around
/// `middle`.
struct Ellipse {
    middle: DVec2,
    xx: f64,
    xy: f64,
    area: f64,
    left: f64,
}

/// How far off a texel's middle its row is cut, in texels: more than the slack of the G-buffer's edges.
const ROW_SLACK: f64 = 0.01;

/// A row no longer than this is scanned whole.
const SHORT_ROW: usize = 4;

impl ReachedTexels {
    /// Those of `columns` × `rows`; `positions` are the triangle's corners on the mesh and `texels` in the texture, in
    /// texels.
    pub(super) fn of(stamp: &Stamp, reach: Reach, positions: [Vec3; 3], texels: [DVec2; 3], (columns, rows): (Range<u32>, Range<u32>)) -> ReachedTexels {
        let triangle = texels.iter().all(|corner| corner.is_finite()).then_some(texels);
        let whole = ReachedTexels { rows: rows.clone(), columns: columns.clone(), triangle, sphere: None };
        let Some(farthest) = farthest(stamp, reach) else { return whole };
        let [a, b, c] = positions.map(|v| v.as_dvec3());
        let (first, second) = (texels[1] - texels[0], texels[2] - texels[0]);
        let turn = first.perp_dot(second);
        // the way on the mesh of a step of one texel across and down
        let across: DVec3 = ((b - a) * second.y - (c - a) * first.y) / turn;
        let down: DVec3 = ((c - a) * first.x - (b - a) * second.x) / turn;
        let (xx, xy, yy) = (across.dot(across), across.dot(down), down.dot(down));
        let area = xx * yy - xy * xy;
        if !area.is_finite() || area <= MIN_TURN * xx * yy {
            return whole;
        }
        let center = stamp.center.as_dvec3();
        let size = [a, b, c, center].into_iter().map(|p| p.abs().max_element()).fold(0.0, f64::max);
        let farthest = farthest * (1.0 + ROUNDING) + size * ROUNDING * 0.1;
        // the texel under the centre, and how far from it the sphere of that radius cuts the triangle's plane
        let (x, y) = ((center - a).dot(across), (center - a).dot(down));
        let under = DVec2::new(x * yy - y * xy, y * xx - x * xy) / area;
        let off = center - (a + across * under.x + down * under.y);
        let left = farthest * farthest - off.length_squared();
        if !left.is_finite() || !under.is_finite() {
            return whole;
        }
        if left < 0.0 {
            return ReachedTexels { rows: 0..0, columns: 0..0, ..whole };
        }
        let half = DVec2::new((left * yy / area).sqrt(), (left * xx / area).sqrt()) + MARGIN;
        let middle = texels[0] + under;
        ReachedTexels {
            rows: cut(rows, middle.y - half.y, middle.y + half.y),
            columns: cut(columns, middle.x - half.x, middle.x + half.x),
            triangle,
            sphere: Some(Ellipse { middle, xx, xy, area, left }),
        }
    }

    /// The columns of row `y`.
    pub(super) fn row(&self, y: u32) -> Range<u32> {
        let whole = self.columns.clone();
        if whole.len() <= SHORT_ROW {
            return whole;
        }
        let y = f64::from(y) + 0.5;
        let (mut from, mut to) = (f64::NEG_INFINITY, f64::INFINITY);
        if let Some([a, b, c]) = self.triangle {
            // the edges' parts at this height
            let (top, bottom) = (y - ROW_SLACK, y + ROW_SLACK);
            (from, to) = (f64::INFINITY, f64::NEG_INFINITY);
            for (start, end) in [(a, b), (b, c), (c, a)] {
                let (start, end) = if start.y <= end.y { (start, end) } else { (end, start) };
                if start.y > bottom || end.y < top {
                    continue;
                }
                let high = end.y - start.y;
                let at = |y: f64| if high > 0.0 { start.x + (end.x - start.x) * ((y - start.y) / high).clamp(0.0, 1.0) } else { start.x };
                let ends = if high > 0.0 { [at(top), at(bottom)] } else { [start.x, end.x] };
                from = from.min(ends[0]).min(ends[1]);
                to = to.max(ends[0]).max(ends[1]);
            }
        }
        if let Some(Ellipse { middle, xx, xy, area, left }) = &self.sphere {
            let down = y - middle.y;
            let half = (left * xx - area * down * down).max(0.0).sqrt() / xx;
            let middle = middle.x - xy / xx * down;
            from = from.max(middle - half);
            to = to.min(middle + half);
        }
        cut(whole, from - MARGIN, to + MARGIN)
    }
}

/// The texels of `all` whose middles lie from `from` to `to`, and no more than one further at either end. (A float
/// outside the integers' range becomes its end, and NaN 0.)
fn cut(all: Range<u32>, from: f64, to: f64) -> Range<u32> {
    let end = all.end.max(all.start);
    let (from, to) = ((from - 0.5).floor() as u32, ((to - 0.5).ceil() as u32).saturating_add(1));
    from.clamp(all.start, end)..to.clamp(all.start, end)
}

#[cfg(test)]
mod tests {
    use texturecraft_geom::uv_bary;

    use super::super::{past_slack, round_reach};
    use super::*;

    const SIDE: u32 = 96;

    /// Numbers in `0..1` from `state`.
    fn draw(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 8) as f32 / 16_777_216.0
    }

    /// Whether the rasterizer's own tests let `stamp` paint at `position`.
    fn paints(stamp: &Stamp, reach: Reach, position: Vec3, texel_side: f32) -> bool {
        let offset = position - stamp.center;
        let read_at = reach.read_at(stamp, position);
        let (x, y) = (read_at.dot(stamp.tangent) / stamp.radius, read_at.dot(stamp.bitangent) / stamp.radius);
        x * x + y * y <= 2.0
            && match reach {
                Reach::Plane => offset.dot(stamp.normal).abs() <= stamp.radius * stamp.depth,
                Reach::Round { slack } => round_reach(offset, stamp.normal, stamp.radius, slack * texel_side).powi(2) <= 2.0,
                Reach::Fading { slack, .. } => past_slack(offset.distance(read_at), stamp.radius, slack * texel_side) < stamp.radius,
            }
    }

    #[test]
    fn every_texel_a_stamp_can_paint_is_kept_and_a_small_stamp_visits_few() {
        let mut state = 7;
        let (mut painted, mut small) = (0, 0);
        for round in 0..1500 {
            let mut point = |size: f32| Vec3::from_array(std::array::from_fn(|_| (draw(&mut state) - 0.5) * size));
            // a third of the triangles nearly edges on the mesh, far from the origin in another
            let shift = if round % 3 == 0 { Vec3::new(700.0, -300.0, 90.0) } else { Vec3::ZERO };
            let positions = [point(4.0), point(4.0), point(4.0) * if round % 3 == 1 { 0.05 } else { 1.0 }].map(|p| p + shift);
            let (Some(normal), Some(side)) = (point(1.0).try_normalize(), point(1.0).try_normalize()) else { continue };
            let Some(tangent) = (side - normal * normal.dot(side)).try_normalize() else { continue };
            let eye = point(20.0) + shift;
            let weights = [draw(&mut state), draw(&mut state)];
            let on = positions[0].lerp(positions[1], weights[0]).lerp(positions[2], weights[1]);
            let stamp = Stamp {
                center: on + normal * (draw(&mut state) - 0.5) * 0.4,
                normal,
                tangent,
                bitangent: normal.cross(tangent) * if round % 2 == 0 { 1.0 } else { -1.0 },
                radius: 0.02 + draw(&mut state).powi(3),
                flow: 1.0,
                hardness: 1.0,
                depth: 0.3 + draw(&mut state) * 2.0,
                seed: 0,
                source: None,
            };
            let texels = std::array::from_fn(|_| DVec2::new(f64::from(draw(&mut state)), f64::from(draw(&mut state))) * f64::from(SIDE));
            let slack = draw(&mut state) * 8.0;
            let area = (positions[1] - positions[0]).cross(positions[2] - positions[0]).length();
            let texel_side = (area / (texels[1] - texels[0]).perp_dot(texels[2] - texels[0]).abs() as f32).sqrt();
            for reach in [Reach::Plane, Reach::Round { slack }, Reach::Fading { eye: None, slack }, Reach::Fading { eye: Some(eye), slack }] {
                let reached = ReachedTexels::of(&stamp, reach, positions, texels, (0..SIDE, 0..SIDE));
                let rows: Vec<Range<u32>> = (0..SIDE).map(|y| if reached.rows.contains(&y) { reached.row(y) } else { 0..0 }).collect();
                assert!(rows.iter().all(|row| row.end <= SIDE));
                small += usize::from(rows.iter().map(ExactSizeIterator::len).sum::<usize>() < (SIDE * SIDE) as usize / 8);
                for (x, y) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y))) {
                    let Some([b, c]) = uv_bary(texels, (x, y), 1e-6) else { continue };
                    let position = positions[0] * (1.0 - b - c) + positions[1] * b + positions[2] * c;
                    if paints(&stamp, reach, position, texel_side) {
                        painted += 1;
                        assert!(rows[y as usize].contains(&x), "round {round} {reach:?}: ({x}, {y}) not in {:?}", rows[y as usize]);
                    }
                }
            }
        }
        assert!(painted > 100_000, "the stamps reach the triangles: {painted}");
        assert!(small > 2_000, "most stamps are small: {small}");
    }

    #[test]
    fn a_stamp_that_says_too_little_scans_the_whole_triangle() {
        let stamp = Stamp {
            center: Vec3::ZERO,
            normal: Vec3::Y,
            tangent: Vec3::X,
            bitangent: Vec3::Z,
            radius: 0.1,
            flow: 1.0,
            hardness: 1.0,
            depth: 1.0,
            seed: 0,
            source: None,
        };
        let corners = [Vec3::ZERO, Vec3::X, Vec3::Z];
        let texels = [DVec2::ZERO, DVec2::new(90.0, 0.0), DVec2::new(0.0, 90.0)];
        let reached = |stamp: &Stamp, corners, texels| {
            let reached = ReachedTexels::of(stamp, Reach::Plane, corners, texels, (0..90, 5..90));
            (reached.columns, reached.rows)
        };
        assert_eq!(reached(&stamp, corners, texels), (0..18, 5..18));
        let all = (0..90, 5..90);
        assert_eq!(reached(&Stamp { tangent: Vec3::Y, ..stamp }, corners, texels), all, "its axes not apart");
        assert_eq!(reached(&Stamp { radius: f32::NAN, ..stamp }, corners, texels), all);
        assert_eq!(reached(&stamp, [Vec3::ZERO, Vec3::X, Vec3::X * 2.0], texels), all, "no area on the mesh");
        assert_eq!(reached(&stamp, corners, [DVec2::ZERO; 3]), all, "nor in the texture");
        let (columns, rows) = reached(&Stamp { center: Vec3::Y * 3.0, ..stamp }, corners, texels);
        assert!(columns.is_empty() && rows.is_empty(), "the triangle out of reach");
    }
}
