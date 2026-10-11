//! Property-based invariants for the allocator.
//!
//! Invariants we prove hold across random alloc/free sequences:
//!
//! 1. **No overlap**: any two live allocations have disjoint `[offset, offset+size)` ranges.
//! 2. **In-bounds**: every live allocation satisfies `offset + size <= capacity`.
//! 3. **Round-trip**: after allocating N blocks then freeing them all (any order),
//!    `total_free_space == capacity` and `live_allocs == 0`.
//! 4. **Storage conservation**: at any moment, `sum(live alloc sizes) + total_free_space ==
//!    capacity`.
//! 5. **Alignment**: `allocate_aligned(size, align)` always returns an offset divisible by `align`.

use holeinone::{AllocError, Allocator};
use proptest::collection::vec;
use proptest::prelude::*;

/// Minimal non-empty sequence of alloc sizes.
fn sizes_strategy() -> impl Strategy<Value = Vec<u32>> {
    vec(1u32..=1024, 1..64)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Invariant 1 + 2: no overlap, in-bounds.
    #[test]
    fn allocs_are_disjoint_and_in_bounds(sizes in sizes_strategy()) {
        const CAPACITY: u32 = 1 << 18;
        let mut alloc = Allocator::new(u64::from(CAPACITY));
        let mut live = Vec::new();
        for s in &sizes {
            if let Ok(x) = alloc.allocate(u64::from(*s)) {
                live.push(x);
            }
        }
        // In-bounds
        for a in &live {
            let sz = alloc.info(a).size;
            prop_assert!(a.offset().saturating_add(sz) <= u64::from(CAPACITY));
        }
        // No overlap
        for (i, a) in live.iter().enumerate() {
            let a_sz = alloc.info(a).size;
            for b in live.iter().skip(i + 1) {
                let b_sz = alloc.info(b).size;
                let a_end = a.offset() + a_sz;
                let b_end = b.offset() + b_sz;
                prop_assert!(
                    a_end <= b.offset() || b_end <= a.offset(),
                    "overlap: {:?} vs {:?}",
                    (a.offset(), a_sz),
                    (b.offset(), b_sz)
                );
            }
        }
    }

    /// Invariant 3: alloc-then-free-all returns to initial storage.
    #[test]
    fn round_trip_returns_full_capacity(sizes in sizes_strategy()) {
        const CAPACITY: u32 = 1 << 18;
        let mut alloc = Allocator::new(u64::from(CAPACITY));
        let mut live = Vec::new();
        for s in &sizes {
            if let Ok(x) = alloc.allocate(u64::from(*s)) {
                live.push(x);
            }
        }
        for a in live {
            alloc.free(a);
        }
        prop_assert_eq!(alloc.stats().allocations, 0);
        prop_assert_eq!(alloc.stats().free, u64::from(CAPACITY));
    }

    /// Invariant 4: storage conservation. After any prefix of alloc/free
    /// ops, `sum(live sizes) + free_space == capacity`. Unsplittable
    /// blocks may not be accounted for in `largest_free_region` but the
    /// `total_free_space` sum must always balance.
    #[test]
    fn storage_conservation(sizes in sizes_strategy(), free_indices in vec(any::<u16>(), 0..32)) {
        const CAPACITY: u32 = 1 << 18;
        let mut alloc = Allocator::new(u64::from(CAPACITY));
        let mut live = Vec::new();
        for s in &sizes {
            if let Ok(x) = alloc.allocate(u64::from(*s)) {
                live.push(x);
            }
        }
        for i in free_indices {
            if live.is_empty() { break; }
            let idx = (i as usize) % live.len();
            let removed = live.swap_remove(idx);
            alloc.free(removed);
        }
        let live_sum: u64 = live.iter().map(|a| alloc.info(a).size).sum();
        let free_space = alloc.stats().free;
        prop_assert_eq!(live_sum + free_space, u64::from(CAPACITY));
    }

    /// Invariant: grow preserves existing allocations and extends
    /// available free space by exactly `additional`.
    #[test]
    fn grow_preserves_live_sum_and_extends_capacity(
        sizes in sizes_strategy(),
        grow_by in 1024u32..=16384
    ) {
        const CAPACITY: u32 = 1 << 16;
        let mut alloc = Allocator::new(u64::from(CAPACITY));
        let mut live = Vec::new();
        for s in &sizes {
            if let Ok(x) = alloc.allocate(u64::from(*s)) {
                live.push(x);
            }
        }
        let live_sum_before: u64 = live.iter()
            .map(|a| alloc.info(a).size)
            .sum();
        let free_before = alloc.stats().free;

        alloc.grow(u64::from(grow_by)).expect("grow");

        // Capacity increased by exactly `grow_by`.
        prop_assert_eq!(alloc.capacity(), u64::from(CAPACITY + grow_by));
        // Live-allocation offsets + sizes are unchanged.
        let live_sum_after: u64 = live.iter()
            .map(|a| alloc.info(a).size)
            .sum();
        prop_assert_eq!(live_sum_before, live_sum_after);
        // Free space grew by exactly `grow_by`.
        let free_after = alloc.stats().free;
        prop_assert_eq!(free_after, free_before + u64::from(grow_by));
    }

    /// Invariant: `iter_live` enumerates every live allocation, no
    /// more, no less. Each iterated entry matches an issued one.
    #[test]
    fn iter_live_matches_issued_allocations(sizes in sizes_strategy()) {
        const CAPACITY: u32 = 1 << 18;
        let mut alloc = Allocator::new(u64::from(CAPACITY));
        let mut issued = Vec::new();
        for s in &sizes {
            if let Ok(x) = alloc.allocate(u64::from(*s)) {
                issued.push(x);
            }
        }

        let live: Vec<_> = alloc.allocations().collect();
        prop_assert_eq!(live.len(), issued.len());

        // Every iterated offset matches exactly one issued allocation.
        let mut iter_offsets: Vec<u64> = live.iter().map(|l| l.offset).collect();
        iter_offsets.sort_unstable();
        let mut issued_offsets: Vec<u64> = issued.iter().map(holeinone::Allocation::offset).collect();
        issued_offsets.sort_unstable();
        prop_assert_eq!(iter_offsets, issued_offsets);
    }

    /// Invariant 5: `allocate_aligned` honours alignment.
    #[test]
    fn aligned_allocs_are_aligned(
        size in 1u32..=4096,
        align_log2 in 0u32..16,
        burn_bytes in 0u32..512
    ) {
        const CAPACITY: u32 = 1 << 18;
        let mut alloc = Allocator::new(u64::from(CAPACITY));
        // Burn some bytes so the aligned alloc's raw offset isn't
        // trivially 0.
        if burn_bytes > 0 {
            let _ = alloc.allocate(u64::from(burn_bytes));
        }
        let alignment = 1u32 << align_log2;
        match alloc.allocate_aligned(u64::from(size), u64::from(alignment)) {
            Ok(a) => prop_assert_eq!(a.offset() % u64::from(alignment), 0),
            Err(AllocError::OutOfSpace | AllocError::OutOfNodes) => {
                // Over-allocation may exceed capacity for large alignments;
                // that's expected and not a property violation.
            }
            Err(e) => prop_assert!(false, "unexpected error: {:?}", e),
        }
    }
}
