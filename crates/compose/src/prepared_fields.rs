use std::sync::{Arc, Weak};

use texturecraft_core::BakedMap;
use texturecraft_geom::{Mesh, UvGBuffer};

use crate::baked_maps::{BakedMaps, Texels};
use crate::eval::{Inputs, prepare_texture_set_graphs_in};
use crate::field_cache::SetFieldCache;

/// What one texture set's graph preparations keep for the next: the fields of the graphs reading the stack, with the
/// cooks they were made from, so that a stroke prepares only the graphs that read what it painted (see [`SetFieldCache`]).
///
/// The fields' keys do not hold the mesh and know baked maps by address only: they are dropped when either changes. The
/// weak references keep the addresses compared here from being used again.
#[derive(Debug)]
pub struct PreparedFields {
    fields: SetFieldCache,
    mesh: Weak<Mesh>,
    gbuf: Weak<UvGBuffer>,
    baked: Vec<(BakedMap, Weak<Texels>)>,
}

impl Default for PreparedFields {
    fn default() -> Self {
        PreparedFields { fields: SetFieldCache::for_preparation(), mesh: Weak::new(), gbuf: Weak::new(), baked: Vec::new() }
    }
}

impl PreparedFields {
    /// [`crate::eval::prepare_texture_set_graphs`], taking the fields nothing changed for from the preparations before.
    /// `mesh` and `gbuf` are those of `inp`. Every graph use of the set then has its cook in `inp`'s store, also those
    /// whose field was kept. A preparation whose store is cancelled leaves early and keeps what it found and made so far.
    pub fn prepare(&mut self, inp: &Inputs, mesh: &Arc<Mesh>, gbuf: &Arc<UvGBuffer>) {
        self.bind(mesh, gbuf, inp.baked);
        prepare_texture_set_graphs_in(inp, &mut self.fields);
    }

    fn bind(&mut self, mesh: &Arc<Mesh>, gbuf: &Arc<UvGBuffer>, baked: &BakedMaps) {
        let same_baked = self.baked.len() == baked.maps.len()
            && self.baked.iter().zip(&baked.maps).all(|((map, held), (other, texels))| map == other && std::ptr::eq(held.as_ptr(), Arc::as_ptr(texels)));
        if same_baked && std::ptr::eq(self.mesh.as_ptr(), Arc::as_ptr(mesh)) && std::ptr::eq(self.gbuf.as_ptr(), Arc::as_ptr(gbuf)) {
            return;
        }

        self.fields.clear();
        self.mesh = Arc::downgrade(mesh);
        self.gbuf = Arc::downgrade(gbuf);
        self.baked = baked.maps.iter().map(|(map, texels)| (*map, Arc::downgrade(texels))).collect();
    }

    /// Whether the memory is better given back now than at the next preparation: the cache ledger asked for it, or the mesh
    /// is gone.
    pub fn is_spent(&self) -> bool {
        self.fields.evicted() || (!self.fields.is_empty() && self.mesh.strong_count() == 0)
    }

    /// The fields held, their cooks' bytes included.
    pub fn fields(&self) -> &SetFieldCache {
        &self.fields
    }

    #[cfg(test)]
    pub(crate) fn fields_mut(&mut self) -> &mut SetFieldCache {
        &mut self.fields
    }
}
