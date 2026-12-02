use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

struct CacheEntry {
    value: Vec<u8>,
    stamp: u64,
}

/// Byte-weighted LRU cache enforcing a strict upper bound on stored payload bytes.
pub struct ByteLruCache<K = (String, i32, i32, u8)> {
    max_bytes: usize,
    total_bytes: usize,
    next_stamp: u64,
    entries: HashMap<K, CacheEntry>,
    order: VecDeque<(u64, K)>,
}

impl<K: Eq + Hash + Clone> ByteLruCache<K> {
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            next_stamp: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    #[must_use]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    pub fn get(&mut self, key: &K) -> Option<Vec<u8>> {
        if !self.entries.contains_key(key) {
            return None;
        }
        let stamp = self.alloc_stamp();
        let out = {
            let entry = self.entries.get_mut(key)?;
            entry.stamp = stamp;
            entry.value.clone()
        };
        self.order.push_back((stamp, key.clone()));
        self.compact_order_if_bloated();
        Some(out)
    }

    pub fn insert(&mut self, key: K, value: Vec<u8>) {
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes -= prev.value.len();
        }
        if self.max_bytes == 0 || value.len() > self.max_bytes {
            return;
        }

        while self.total_bytes.saturating_add(value.len()) > self.max_bytes {
            let Some((stamp, oldest_key)) = self.order.pop_front() else {
                break;
            };
            if let Some(current) = self.entries.get(&oldest_key)
                && current.stamp == stamp
            {
                let removed = self.entries.remove(&oldest_key).unwrap();
                self.total_bytes -= removed.value.len();
            }
        }

        let stamp = self.alloc_stamp();
        self.total_bytes += value.len();
        self.entries.insert(key.clone(), CacheEntry { value, stamp });
        self.order.push_back((stamp, key));
        self.compact_order_if_bloated();
    }

    fn alloc_stamp(&mut self) -> u64 {
        let s = self.next_stamp;
        self.next_stamp = self.next_stamp.wrapping_add(1);
        s
    }

    fn compact_order_if_bloated(&mut self) {
        let limit = self.entries.len().saturating_mul(4).max(64);
        if self.order.len() <= limit {
            return;
        }
        let mut live: Vec<(u64, K)> = self
            .entries
            .iter()
            .map(|(k, e)| (e.stamp, k.clone()))
            .collect();
        live.sort_by_key(|(stamp, _)| *stamp);
        self.order = live.into();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_ceiling_and_lru_eviction() {
        let mut cache = ByteLruCache::new(10);
        cache.insert("a", vec![1; 4]);
        cache.insert("b", vec![2; 4]);
        assert_eq!(cache.total_bytes(), 8);
        assert_eq!(cache.len(), 2);

        // Touch "a" so "b" becomes least recently used.
        assert_eq!(cache.get(&"a").as_deref(), Some(&[1u8; 4][..]));

        cache.insert("c", vec![3; 4]);
        assert_eq!(cache.total_bytes(), 8);
        assert!(cache.get(&"b").is_none());
        assert!(cache.get(&"a").is_some());
        assert!(cache.get(&"c").is_some());

        // Single entry larger than max_bytes must be skipped without evicting existing entries.
        cache.insert("oversize", vec![9; 11]);
        assert_eq!(cache.total_bytes(), 8);
        assert!(cache.get(&"oversize").is_none());
        assert!(cache.get(&"a").is_some());

        // Replacing an existing key accounts for the old byte weight before enforcing ceiling.
        cache.insert("a", vec![4; 7]);
        assert!(cache.total_bytes() <= 10);
        assert_eq!(cache.total_bytes(), 7);
        assert_eq!(cache.get(&"a").as_deref(), Some(&[4u8; 7][..]));
        assert!(cache.get(&"c").is_none());
    }

    #[test]
    fn zero_capacity_never_caches() {
        let mut cache = ByteLruCache::new(0);
        cache.insert("empty", Vec::new());
        cache.insert("one", vec![1]);
        assert_eq!(cache.total_bytes(), 0);
        assert!(cache.is_empty());
    }
}
