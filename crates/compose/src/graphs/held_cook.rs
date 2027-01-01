use std::sync::Arc;

use super::cook_use::CookUse;
use super::{Cooked, GraphStore, GraphUse, lock};

/// The cook a use reads, held by whoever keeps pixels made from it: put back with [`GraphStore::restore_use`], the store
/// has it in memory again whatever became of its own copy (replaced by a later cook, spilled, or left behind in the store
/// of a preparation that was stopped).
#[derive(Clone, Debug)]
pub(crate) struct HeldCook {
    use_: GraphUse,
    cook: CookUse,
    cooked: Arc<Cooked>,
}

impl HeldCook {
    /// Bytes the cook holds in memory.
    pub(crate) fn bytes(&self) -> usize {
        self.cooked.resident_bytes()
    }
}

impl GraphStore {
    /// Whether this store's renders were told to stop: what was composited since may miss graphs.
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cooks.cancel.is_cancelled()
    }

    /// The cook `use_` read last, when it is in memory.
    pub(crate) fn hold_use(&self, use_: &GraphUse) -> Option<HeldCook> {
        let cook = lock(&self.cooks.uses).get(use_).cloned()?;
        let cooked = self.resident_cook(&cook.key)?;
        Some(HeldCook { use_: use_.clone(), cook, cooked })
    }

    /// Makes `held` the cook its use reads, in memory, as if it had been cooked now.
    pub(crate) fn restore_use(&self, held: &HeldCook) {
        self.cooks.cooks.insert(held.cook.key.clone(), Ok(held.cooked.clone()));
        lock(&self.cooks.uses).insert(held.use_.clone(), held.cook.clone());
        lock(&self.cooks.problems).remove(&held.use_);
    }
}
