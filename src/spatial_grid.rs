use std::sync::atomic::{AtomicI32, Ordering};
use rayon::prelude::*;

use crate::constants::HASH_BUCKETS;

pub const MIN_HASH_BUCKETS: usize = 4_096;
pub const MAX_HASH_BUCKETS: usize = 262_144;

/// Dynamic power-of-two spatial hash with zero per-frame allocations after warm-up.
/// Scales buckets to `(entity_count * 4).next_power_of_two().clamp(4096, 262_144)`
/// so mega-dishes with 50,000–100,000+ entities maintain near-zero hash collisions
/// with identical neighbor query results.
pub struct SpatialHashGrid {
    heads: Vec<AtomicI32>,
    next: Vec<i32>,
    mask: usize,
    pub inv_cell_size: f64,
}

impl SpatialHashGrid {
    pub fn new(cell_size: f64, initial_capacity: usize) -> Self {
        let initial_buckets = initial_capacity
            .saturating_mul(4)
            .next_power_of_two()
            .clamp(MIN_HASH_BUCKETS, MAX_HASH_BUCKETS);
        Self {
            heads: (0..initial_buckets).map(|_| AtomicI32::new(-1)).collect(),
            next: vec![-1; initial_capacity],
            mask: initial_buckets - 1,
            inv_cell_size: 1.0 / cell_size.max(1e-6),
        }
    }

    #[inline(always)]
    pub fn bucket_count(&self) -> usize {
        self.heads.len()
    }

    #[inline(always)]
    pub fn bucket_coords(&self, x: f64, y: f64) -> (i32, i32) {
        (
            (x * self.inv_cell_size).floor() as i32,
            (y * self.inv_cell_size).floor() as i32,
        )
    }

    #[inline(always)]
    pub fn hash_with_mask(ix: i32, iy: i32, mask: usize) -> usize {
        let h = (ix.wrapping_mul(73_856_093)) ^ (iy.wrapping_mul(19_349_663));
        (h as usize) & mask
    }

    #[inline(always)]
    pub fn hash_coords(ix: i32, iy: i32) -> usize {
        Self::hash_with_mask(ix, iy, HASH_BUCKETS - 1)
    }

    #[inline(always)]
    pub fn hash_bucket(&self, ix: i32, iy: i32) -> usize {
        Self::hash_with_mask(ix, iy, self.mask)
    }

    #[inline(always)]
    pub fn bucket_head(&self, hash: usize) -> i32 {
        self.heads[hash].load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn next_in_bucket(&self, idx: usize) -> i32 {
        self.next[idx]
    }

    /// Dynamically resizes bucket storage to `(count * 4).next_power_of_two().clamp(4096, 262_144)`
    /// (shrinking only when usage drops by >= 4x to prevent boundary thrashing), clears heads,
    /// and inserts all `0..count` entities via intrusive linked lists.
    pub fn clear_and_insert<F>(&mut self, count: usize, pos_fn: F)
    where
        F: Fn(usize) -> (f64, f64) + Sync,
    {
        let target_buckets = count
            .saturating_mul(4)
            .min(MAX_HASH_BUCKETS)
            .next_power_of_two()
            .clamp(MIN_HASH_BUCKETS, MAX_HASH_BUCKETS);
        if target_buckets > self.heads.len() || target_buckets.saturating_mul(4) <= self.heads.len() {
            self.heads = (0..target_buckets).map(|_| AtomicI32::new(-1)).collect();
            self.mask = target_buckets - 1;
        } else if self.heads.len() < 16_384 {
            for h in &self.heads { h.store(-1, Ordering::Relaxed); }
        } else {
            self.heads.par_chunks(4096).for_each(|ch| {
                for h in ch { h.store(-1, Ordering::Relaxed); }
            });
        }
        let insert_count = count.min(i32::MAX as usize);
        if self.next.len() < insert_count { self.next.resize(insert_count, -1); }

        let mask = self.mask;
        let inv_cs = self.inv_cell_size;
        if insert_count < 4_096 {
            for i in 0..insert_count {
                let (x, y) = pos_fn(i);
                if !x.is_finite() || !y.is_finite() { self.next[i] = -1; continue; }
                let ix = (x * inv_cs).floor() as i32;
                let iy = (y * inv_cs).floor() as i32;
                let h = Self::hash_with_mask(ix, iy, mask);
                self.next[i] = self.heads[h].swap(i as i32, Ordering::Relaxed);
            }
        } else {
            let heads = &self.heads;
            const HASH_CHUNK: usize = 2048;
            self.next[..insert_count]
                .par_chunks_mut(HASH_CHUNK)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let base = ci * HASH_CHUNK;
                    for (k, next_slot) in chunk.iter_mut().enumerate() {
                        let i = base + k;
                        let (x, y) = pos_fn(i);
                        if !x.is_finite() || !y.is_finite() { *next_slot = -1; continue; }
                        let ix = (x * inv_cs).floor() as i32;
                        let iy = (y * inv_cs).floor() as i32;
                        let h = Self::hash_with_mask(ix, iy, mask);
                        *next_slot = heads[h].swap(i as i32, Ordering::Relaxed);
                    }
                });
        }
    }

    /// Scans center-first 3x3 buckets around `(x, y)` with deduplication on hash collisions
    /// and a strict `max_checks` cap for dense clusters.
    #[inline]
    pub fn query_3x3<F>(&self, x: f64, y: f64, max_checks: usize, mut visitor: F)
    where
        F: FnMut(usize) -> bool,
    {
        if max_checks == 0 || !x.is_finite() || !y.is_finite() {
            return;
        }
        let (cx, cy) = self.bucket_coords(x, y);
        const OFFSETS: [(i32, i32); 9] = [
            (0, 0),
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
        ];

        let mut seen = [usize::MAX; 9];
        let mut seen_count = 0usize;
        let mut checks = 0usize;
        let mask = self.mask;

        for &(dx, dy) in &OFFSETS {
            let h = Self::hash_with_mask(cx.wrapping_add(dx), cy.wrapping_add(dy), mask);
            let mut duplicate = false;
            for k in 0..seen_count {
                if seen[k] == h {
                    duplicate = true;
                    break;
                }
            }
            if duplicate {
                continue;
            }
            seen[seen_count] = h;
            seen_count += 1;

            let mut cur = self.heads[h].load(Ordering::Relaxed);
            while cur >= 0 {
                let idx = cur as usize;
                if idx >= self.next.len() {
                    break;
                }
                cur = self.next[idx];
                checks += 1;
                if visitor(idx) || checks >= max_checks {
                    return;
                }
            }
        }
    }

    /// Scans center-first 5x5 buckets around `(x, y)` (used by Senseocyte/Stereocyte sensors
    /// covering the full 0.09 world-unit sensing range) with deduplication and `max_checks` cap.
    #[inline]
    pub fn query_5x5<F>(&self, x: f64, y: f64, max_checks: usize, mut visitor: F)
    where
        F: FnMut(usize) -> bool,
    {
        if max_checks == 0 || !x.is_finite() || !y.is_finite() {
            return;
        }
        let (cx, cy) = self.bucket_coords(x, y);
        const OFFSETS: [(i32, i32); 25] = [
            (0, 0),
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
            (-1, -1),
            (2, 0),
            (-2, 0),
            (0, 2),
            (0, -2),
            (2, 1),
            (2, -1),
            (-2, 1),
            (-2, -1),
            (1, 2),
            (-1, 2),
            (1, -2),
            (-1, -2),
            (2, 2),
            (-2, 2),
            (2, -2),
            (-2, -2),
        ];

        let mut seen = [usize::MAX; 25];
        let mut seen_count = 0usize;
        let mut checks = 0usize;
        let mask = self.mask;

        for &(dx, dy) in &OFFSETS {
            let h = Self::hash_with_mask(cx.wrapping_add(dx), cy.wrapping_add(dy), mask);
            let mut duplicate = false;
            for k in 0..seen_count {
                if seen[k] == h {
                    duplicate = true;
                    break;
                }
            }
            if duplicate {
                continue;
            }
            seen[seen_count] = h;
            seen_count += 1;

            let mut cur = self.heads[h].load(Ordering::Relaxed);
            while cur >= 0 {
                let idx = cur as usize;
                if idx >= self.next.len() {
                    break;
                }
                cur = self.next[idx];
                checks += 1;
                if visitor(idx) || checks >= max_checks {
                    return;
                }
            }
        }
    }

    /// Scans all buckets within `radius` world units around `(x, y)` (span clamped to `1..=6`)
    /// with hash-collision deduplication and a strict `max_checks` cap.
    #[inline]
    pub fn query_radius<F>(&self, x: f64, y: f64, radius: f64, max_checks: usize, mut visitor: F)
    where
        F: FnMut(usize) -> bool,
    {
        if max_checks == 0
            || self.heads.is_empty()
            || !x.is_finite()
            || !y.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !self.inv_cell_size.is_finite()
            || self.inv_cell_size <= 0.0
        {
            return;
        }
        let span = (radius * self.inv_cell_size).ceil().clamp(1.0, 6.0) as i32;
        let (cx, cy) = self.bucket_coords(x, y);
        let mut seen_ht = [u32::MAX; 256];
        let mut seen_count = 0usize;
        let mut checks = 0usize;

        for dy in -span..=span {
            for dx in -span..=span {
                let hash = self.hash_bucket(cx.wrapping_add(dx), cy.wrapping_add(dy));
                let h32 = hash as u32;
                let mut slot = (hash ^ (hash >> 8)) & 255;
                let mut duplicate = false;
                loop {
                    let entry = seen_ht[slot];
                    if entry == h32 {
                        duplicate = true;
                        break;
                    }
                    if entry == u32::MAX {
                        if seen_count < 169 {
                            seen_ht[slot] = h32;
                            seen_count += 1;
                        } else {
                            duplicate = true;
                        }
                        break;
                    }
                    slot = (slot + 1) & 255;
                }
                if duplicate {
                    continue;
                }

                let mut cur = self.heads[hash].load(Ordering::Relaxed);
                while cur >= 0 {
                    let idx = cur as usize;
                    if idx >= self.next.len() {
                        break;
                    }
                    cur = self.next[idx];
                    checks += 1;
                    if visitor(idx) || checks >= max_checks {
                        return;
                    }
                }
            }
        }
    }
}