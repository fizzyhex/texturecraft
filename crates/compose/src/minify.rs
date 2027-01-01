//! How an image or a graph's render read smaller than it is stored is filtered under the measured rules.

use texturecraft_core::MinifiedReads;
use texturecraft_geom::glam::Vec2;

/// The offsets of the reads, in thirds of the texel across and down, and their weights in sixteenths. A 3 × 3 tent whose
/// last read lands on the centre: the original gives the centre 5 and leaves that corner out.
const READS: [(f32, f32, f32); 8] =
    [(0.0, 0.0, 5.0), (-1.0, -1.0, 1.0), (0.0, -1.0, 2.0), (1.0, -1.0, 1.0), (-1.0, 0.0, 2.0), (1.0, 0.0, 2.0), (-1.0, 1.0, 1.0), (0.0, 1.0, 2.0)];
const WHOLE: f32 = 16.0;
/// The one read of [`MinifiedReads::Once`].
const READ: [(f32, f32, f32); 1] = [(0.0, 0.0, WHOLE)];

/// How far a bilinear graph's levels lag behind the one of a texel's size.
const BILINEAR_BIAS: f32 = 1.5;
/// How much steeper than a straight blend it goes from level to level.
const BILINEAR_STEEPNESS: f32 = 1.5;

/// How a minified graph's render is read under the measured rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphReads {
    /// Prefiltered, as [`Minify::new`] has it.
    Filtered(MinifiedReads),
    /// Set to bilinear filtering, as [`Minify::bilinear`] has it.
    Bilinear,
}

impl GraphReads {
    /// The reads of a texel that spans `sides` (image units) of a render of `size` pixels.
    pub fn minify(self, sides: [Vec2; 2], size: Vec2) -> Minify {
        match self {
            GraphReads::Filtered(reads) => Minify::new(reads, sides, size),
            GraphReads::Bilinear => Minify::bilinear(sides, size),
        }
    }
}

/// A texel's reads of an image: a tent of nine a third of the texel apart, each from the mip levels around a third of
/// the texel's shorter side. Between one and two image pixels per texel it fades in over the single read of the full image.
///
/// Measured on the stored results of projects made of one fabric graph tiled 5.9, 8.03, 4.5 and 1.57 times over a set
/// of the graph's own size: with free weights per pixel the fits give exactly these reads, and the opacity's mean error
/// falls from 3.4, 3.9, 2.3 and 0.53 8-bit steps to 0.30 each, what rounding the stored values leaves. That the shorter
/// side counts, and that the reads lie along the texel's own sides, was measured on two projects of tri-planar fills:
/// the longer side, the sides' mean, a square along the image's axes and more reads along the longer side are all worse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Minify {
    /// A third of the texel's step across and down, in image units (0 … 1 across the image once).
    step: [Vec2; 2],
    /// The mip level the reads take (0 is the image) and how far they lean to the next one.
    level: usize,
    lean: f32,
    /// The share of the reads below against the single one of the full image.
    share: f32,
    reads: &'static [(f32, f32, f32)],
}

impl Minify {
    /// The reads of a texel that spans `across` and `down` (image units) of an image of `size` pixels.
    pub fn new(reads: MinifiedReads, [across, down]: [Vec2; 2], size: Vec2) -> Minify {
        let sides = [(across * size).length(), (down * size).length()];
        let once = reads == MinifiedReads::Once;
        let span = if once { (sides[0] * sides[1]).sqrt() } else { sides[0].min(sides[1]) };
        if !(span.is_finite() && span > 1.0 && across.is_finite() && down.is_finite()) {
            return Minify { step: [Vec2::ZERO; 2], level: 0, lean: 0.0, share: 0.0, reads: &READS };
        }
        if once {
            let detail = span.log2();
            return Minify { step: [Vec2::ZERO; 2], level: detail as usize, lean: detail.fract(), share: 1.0, reads: &READ };
        }
        let detail = (span / 3.0).log2().max(0.0);
        let between = detail.fract();
        // the original goes from level to level steeper than a straight blend
        let lean = between * between * between * (between * (between * 6.0 - 15.0) + 10.0);
        Minify { step: [across / 3.0, down / 3.0], level: detail as usize, lean, share: (span - 1.0).min(1.0), reads: &READS }
    }

    /// The one read, as stored, of a graph set to bilinear filtering and tiled over the UVs.
    ///
    /// Measured on the stored results of public samples, on sets of the graph's own size: 3 image pixels per texel read
    /// the image, 5 the first level below it, 4 the mean of both (free weights per pixel give exactly that), 32 the mean
    /// of the third and fourth, and 14 the second with nearly a quarter of the third. Only a tiling of 15 x 2 tells the sides
    /// apart: it fits their mean, not the longer, the shorter or the geometric mean.
    pub fn bilinear([across, down]: [Vec2; 2], size: Vec2) -> Minify {
        let span = ((across * size).length() + (down * size).length()) / 2.0;
        let detail = if span.is_finite() && span > 1.0 { (span.log2() - BILINEAR_BIAS).max(0.0) } else { 0.0 };
        let lean = ((detail.fract() - 0.5) * BILINEAR_STEEPNESS + 0.5).clamp(0.0, 1.0);
        Minify { step: [Vec2::ZERO; 2], level: detail as usize, lean, share: 1.0, reads: &READ }
    }

    /// Whether any read takes a level below the image itself.
    pub fn reads_mips(&self) -> bool {
        self.share > 0.0 && (self.level > 0 || self.lean > 0.0)
    }

    /// The value at `uv`, `at` giving the bilinear value of a mip level (0 is the image) at an image coordinate.
    pub fn read(&self, uv: Vec2, at: impl Fn(Vec2, usize) -> [f32; 4]) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut add = |value: [f32; 4], weight: f32| {
            for (total, value) in sum.iter_mut().zip(value) {
                *total += value * weight;
            }
        };
        if self.share < 1.0 {
            add(at(uv, 0), 1.0 - self.share);
        }
        if self.share > 0.0 {
            for &(x, y, weight) in self.reads {
                let place = uv + self.step[0] * x + self.step[1] * y;
                let weight = self.share * weight / WHOLE;
                if self.lean < 1.0 {
                    add(at(place, self.level), weight * (1.0 - self.lean));
                }
                if self.lean > 0.0 {
                    add(at(place, self.level + 1), weight * self.lean);
                }
            }
        }
        sum
    }
}

/// The reads of a [`Minify`] one by one, ready for many texels of the same size.
#[derive(Clone, Copy, Debug)]
pub struct PreparedReads {
    reads: [PreparedRead; MOST_READS],
    count: usize,
    farthest: Vec2,
}

/// One bilinear read: at a texel's place, moved by `across` and then by `down`, from mip level `level`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PreparedRead {
    pub across: Vec2,
    pub down: Vec2,
    pub level: usize,
    pub weight: f32,
}

/// Every read from two levels, and the one of the full image.
const MOST_READS: usize = 2 * READS.len() + 1;

impl PreparedReads {
    /// The reads in their order: the sum of their values times their weights, in that order, is what
    /// [`Minify::read`] gives, bit for bit.
    pub fn each(&self) -> &[PreparedRead] {
        self.reads.get(..self.count).unwrap_or(&self.reads)
    }

    /// How far from the texel's place the farthest reads lie along each axis of the image.
    pub fn farthest(&self) -> Vec2 {
        self.farthest
    }
}

impl Minify {
    /// Its reads, worked out once for every texel of this size.
    pub fn prepared(&self) -> PreparedReads {
        let mut out = PreparedReads { reads: [PreparedRead::default(); MOST_READS], count: 0, farthest: Vec2::ZERO };
        let mut add = |read: PreparedRead| {
            if let Some(slot) = out.reads.get_mut(out.count) {
                *slot = read;
                out.count += 1;
                out.farthest = out.farthest.max(read.across.abs() + read.down.abs());
            }
        };
        if self.share < 1.0 {
            add(PreparedRead { weight: 1.0 - self.share, ..Default::default() });
        }
        if self.share > 0.0 {
            for &(x, y, weight) in self.reads {
                let (across, down) = (self.step[0] * x, self.step[1] * y);
                let weight = self.share * weight / WHOLE;
                if self.lean < 1.0 {
                    add(PreparedRead { across, down, level: self.level, weight: weight * (1.0 - self.lean) });
                }
                if self.lean > 0.0 {
                    add(PreparedRead { across, down, level: self.level + 1, weight: weight * self.lean });
                }
            }
        }
        out
    }
}

/// The pixels before and after a bilinear read along an axis of `size` pixels, `first` the one before: the axis goes on
/// from its start (`wrap`) or stops at its edge pixels.
pub fn pixel_pair(first: i64, size: usize, wrap: bool) -> [usize; 2] {
    let size = size.max(1);
    if wrap {
        // a remainder costs more than the rest of the read, and nearly every image is a power of two wide
        let first = if size.is_power_of_two() { first as usize & (size - 1) } else { first.rem_euclid(size as i64) as usize };
        [first, if first + 1 == size { 0 } else { first + 1 }]
    } else {
        let last = size as i64 - 1;
        [first.clamp(0, last) as usize, first.saturating_add(1).clamp(0, last) as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads of an image `size` pixels wide of a texel `span` pixels wide and high.
    fn level(span: f32) -> Minify {
        Minify::new(MinifiedReads::Nine, [Vec2::new(span / 1024.0, 0.0), Vec2::new(0.0, span / 1024.0)], Vec2::splat(1024.0))
    }

    #[test]
    fn a_texel_no_larger_than_a_pixel_is_one_read_of_the_image() {
        for span in [0.0, 0.5, 1.0, f32::NAN, f32::INFINITY] {
            let minify = level(span);
            assert!(!minify.reads_mips());
            let reads = std::cell::Cell::new(0);
            let value = minify.read(Vec2::splat(0.25), |at, level| {
                reads.set(reads.get() + 1);
                assert_eq!((at, level), (Vec2::splat(0.25), 0));
                [0.5; 4]
            });
            assert_eq!((value, reads.get()), ([0.5; 4], 1));
        }
    }

    #[test]
    fn the_nine_reads_lie_a_third_of_the_texel_apart_and_keep_a_flat_image() {
        let minify = Minify::new(MinifiedReads::Nine, [Vec2::new(0.03, 0.006), Vec2::new(-0.006, 0.03)], Vec2::splat(1024.0));
        let flat = minify.read(Vec2::ZERO, |_, _| [0.7; 4]);
        assert!((flat[0] - 0.7).abs() < 1e-6);
        // the mean place of the reads: the corner across and down is missing, its weight lies on the centre
        let place = minify.read(Vec2::ZERO, |at, _| [at.x, at.y, 0.0, 0.0]);
        assert!((place[0] + (0.03 - 0.006) / 48.0).abs() < 1e-7 && (place[1] + (0.006 + 0.03) / 48.0).abs() < 1e-7, "{place:?}");
    }

    #[test]
    fn the_level_follows_a_third_of_the_shorter_side() {
        assert_eq!((level(2.9).level, level(2.9).lean), (0, 0.0));
        assert_eq!((level(12.0).level, level(12.0).share), (2, 1.0));
        assert!(level(1.5).share == 0.5 && !level(1.5).reads_mips());
        // measured at 0.42 and 0.585 of the way: 0.355 and 0.656
        assert!((level(3.0 * 2f32.powf(1.42)).lean - 0.355).abs() < 0.005);
        assert!((level(3.0 * 2f32.powf(1.585)).lean - 0.656).abs() < 0.005);
        let long = Minify::new(MinifiedReads::Nine, [Vec2::new(40.0 / 1024.0, 0.0), Vec2::new(0.0, 6.0 / 1024.0)], Vec2::splat(1024.0));
        assert_eq!((long.level, long.lean), (level(6.0).level, level(6.0).lean));
    }

    #[test]
    fn an_old_document_reads_once_at_the_mean_of_the_sides() {
        let sides = [Vec2::new(15.0 / 1024.0, 0.0), Vec2::new(0.0, 2.0 / 1024.0)];
        let minify = Minify::new(MinifiedReads::Once, sides, Vec2::splat(1024.0));
        let reads = std::cell::RefCell::new(Vec::new());
        minify.read(Vec2::splat(0.25), |at, level| {
            reads.borrow_mut().push((at, level));
            [1.0; 4]
        });
        assert_eq!(*reads.borrow(), [(Vec2::splat(0.25), 2), (Vec2::splat(0.25), 3)]);
        assert!(minify.reads_mips() && (minify.lean - (30f32.sqrt().log2() - 2.0)).abs() < 1e-5);
    }

    #[test]
    fn a_bilinear_graph_lags_behind_the_texels_size() {
        let level = |across: f32, down: f32| {
            let sides = [Vec2::new(across / 1024.0, 0.0), Vec2::new(0.0, down / 1024.0)];
            let minify = Minify::bilinear(sides, Vec2::splat(1024.0));
            minify.level as f32 + minify.lean
        };

        assert_eq!([0.0, 0.5, 1.0, 3.0, f32::NAN, f32::INFINITY].map(|span| level(span, span)), [0.0; 6]);
        assert!((level(4.0, 4.0) - 0.5).abs() < 1e-4 && (level(32.0, 32.0) - 3.5).abs() < 1e-4);
        assert!((level(5.0, 5.0) - 1.0).abs() < 0.03, "{}", level(5.0, 5.0));
        assert!((2.1..2.3).contains(&level(14.0, 14.0)), "{}", level(14.0, 14.0));
        // the mean of the sides, turned or not
        assert!((level(15.0, 2.0) - level(8.5, 8.5)).abs() < 1e-4 && (level(2.0, 15.0) - level(8.5, 8.5)).abs() < 1e-4);
    }

    #[test]
    fn a_pair_of_pixels_wraps_or_stops_at_the_edge() {
        for size in [5usize, 8] {
            let end = size as i64 - 1;
            assert_eq!(pixel_pair(end, size, true), [size - 1, 0]);
            assert_eq!(pixel_pair(-1, size, true), [size - 1, 0]);
            assert_eq!(pixel_pair(-1 - 3 * size as i64, size, true), [size - 1, 0]);
            assert_eq!(pixel_pair(end, size, false), [size - 1, size - 1]);
            assert_eq!(pixel_pair(-1, size, false), [0, 0]);
            assert_eq!(pixel_pair(i64::MAX, size, false), [size - 1, size - 1]);
        }
        assert_eq!(pixel_pair(7, 1, true), [0, 0]);
    }
}
