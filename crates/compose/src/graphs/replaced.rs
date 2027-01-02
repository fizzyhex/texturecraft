//! Cooks that no use reads any more. Every edit below a graph filter leaves one behind, a whole texture each. An undo may
//! come back to them, so the last ones are kept; the others are rendered again if they are ever needed.

use std::collections::{BTreeSet, HashMap, VecDeque};

use super::{GraphStore, lock};
use crate::cache_budget::LedgerShare;

/// The keys of those cooks, the longest unread first, with their bytes counted in the app's caches.
#[derive(Default)]
pub(super) struct Replaced {
    order: VecDeque<String>,
    ledger: LedgerShare,
}

impl Replaced {
    /// `key` was read just now.
    fn touch(&mut self, key: &str) {
        self.order.retain(|other| other != key);
        self.order.push_back(key.to_owned());
    }
}

impl GraphStore {
    /// Marks the cook `key` as read now, for the ones no use names: a graph nested in another.
    pub(super) fn touch_cook(&self, key: &str) {
        lock(&self.cooks.replaced).touch(key);
    }

    /// Lets go of cooks no use reads, the longest unread first, until those left take at most `limit` bytes (none when the
    /// app's caches ran out of memory). What a use reads stays, whatever it takes. Returns how many went.
    pub fn release_replaced(&self, limit: usize) -> usize {
        let used: BTreeSet<String> = self.uses().into_values().collect();
        let unread = self.cooks.cooks.values().into_iter().filter_map(|(key, cook)| Some((key, cook.ok()?)));
        let unread: HashMap<String, usize> = unread.filter(|(key, _)| !used.contains(key)).map(|(key, cook)| (key, cook.resident_bytes())).collect();

        let mut replaced = lock(&self.cooks.replaced);
        let Replaced { order, ledger } = &mut *replaced;
        order.retain(|key| unread.contains_key(key));
        let known: BTreeSet<&String> = order.iter().collect();
        let new: BTreeSet<String> = unread.keys().filter(|key| !known.contains(key)).cloned().collect();
        order.extend(new);

        let limit = if ledger.evicted() { 0 } else { limit };
        let mut held: usize = unread.values().sum();
        let mut gone = 0;
        while held > limit
            && let Some(key) = order.pop_front()
        {
            held = held.saturating_sub(unread.get(&key).copied().unwrap_or(0));
            self.cooks.cooks.remove(&key);
            gone += 1;
        }
        ledger.set_bytes(held);
        gone
    }

    /// Bytes of the cooks no use reads, as last counted in the app's caches.
    pub fn replaced_bytes(&self) -> usize {
        lock(&self.cooks.replaced).ledger.bytes()
    }
}
