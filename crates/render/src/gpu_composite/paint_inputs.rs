use super::{BTreeMap, Channel, LayerId, TileImage};

#[derive(Default)]
pub(super) struct PaintInputs {
    pub(super) images: Vec<TileImage>,
    pub(super) indices: BTreeMap<(LayerId, Option<Channel>), u32>,
}

impl PaintInputs {
    pub(super) fn register(&mut self, id: LayerId, channel: Option<Channel>, image: &TileImage) -> u32 {
        *self.indices.entry((id, channel)).or_insert_with(|| {
            // A flatten probe's copy of a paint layer shares the layer's tiles: they are packed once
            let shared = self.images.iter().position(|known| known.same_tiles(image) && known.comps() == image.comps());
            shared.map_or_else(
                || {
                    // A stroke compiles a program a frame: they read a layer of an opened file once between them
                    self.images.push(image.shared());
                    self.images.len() as u32 - 1
                },
                |index| index as u32,
            )
        })
    }
}
