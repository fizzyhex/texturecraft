use super::{ColorPart, ImageRegion, RgbaEncoding, RgbaLevel};

pub(super) struct RgbaRegion {
    pub(super) encoding: RgbaEncoding,
    pub(super) planes: Vec<ImageRegion>,
    /// The halved levels held besides the image, level 1 first: size, encoding and planes each
    pub(super) levels: Vec<RgbaLevel>,
}

impl RgbaRegion {
    /// The planes of the image, then of each level
    pub(super) fn parts_planes(&self) -> impl Iterator<Item = &[ImageRegion]> {
        std::iter::once(self.planes.as_slice()).chain(self.levels.iter().map(|level| level.planes.as_slice()))
    }

    /// Whether an image of these parts takes the same places
    pub(super) fn holds(&self, parts: &[ColorPart<'_>]) -> bool {
        let own = std::iter::once((self.planes[0].size, self.encoding)).chain(self.levels.iter().map(|level| (level.size, level.encoding)));
        own.eq(parts.iter().map(|&(_, size, encoding)| (size, encoding)))
    }
}
