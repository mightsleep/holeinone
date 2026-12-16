//! Unit tests for the allocator core. Property tests + fuzz harness
//! live in `tests/` and `fuzz/`.

use super::{AllocError, Allocator};

#[test]
fn empty_allocator_has_full_storage_free() {
    let mut a = Allocator::new(4096);
    assert!(a.is_empty());
    assert_eq!(a.stats().free, 4096);
    assert_eq!(a.stats().allocations, 0);
    let x = a.allocate(64).unwrap();
    assert!(!a.is_empty());
    a.free(x);
    assert!(a.is_empty());
}

#[test]
fn allocate_zero_size_errors() {
    let mut a = Allocator::new(1024);
    assert_eq!(a.allocate(0), Err(AllocError::ZeroSize));
}

#[test]
fn allocate_exact_size_succeeds() {
    let mut a = Allocator::new(1024);
    let alloc = a.allocate(1024).unwrap();
    assert_eq!(alloc.offset(), 0);
    assert_eq!(a.info(&alloc).size, 1024);
    assert_eq!(a.stats().allocations, 1);
}

#[test]
fn allocate_too_big_errors() {
    let mut a = Allocator::new(1024);
    assert_eq!(a.allocate(2048), Err(AllocError::OutOfSpace));
}

#[test]
fn sequential_allocs_pack_from_start() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(256).unwrap();
    let y = a.allocate(512).unwrap();
    let z = a.allocate(128).unwrap();
    assert_eq!(x.offset(), 0);
    assert_eq!(y.offset(), 256);
    assert_eq!(z.offset(), 768);
}

#[test]
fn free_merges_adjacent_neighbours() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(1024).unwrap();
    let y = a.allocate(1024).unwrap();
    let z = a.allocate(1024).unwrap();
    a.free(x);
    a.free(z);
    // Frag: [1024 free] [1024 used (y)] [1024 free] [1024 unallocated]
    a.free(y);
    // After freeing y everything merges; whole 4096 should be available.
    let big = a.allocate(4096).unwrap();
    assert_eq!(big.offset(), 0);
    assert_eq!(a.info(&big).size, 4096);
}

#[test]
fn storage_report_tracks_free_storage() {
    let mut a = Allocator::new(4096);
    let alloc = a.allocate(1024).unwrap();
    assert_eq!(a.stats().free, 3072);
    a.free(alloc);
    assert_eq!(a.stats().free, 4096);
}

#[test]
fn reset_clears_live_allocations() {
    let mut a = Allocator::new(4096);
    let _x = a.allocate(256).unwrap();
    let _y = a.allocate(512).unwrap();
    assert_eq!(a.stats().allocations, 2);
    a.reset();
    assert_eq!(a.stats().allocations, 0);
    assert_eq!(a.stats().free, 4096);
}

// ---- regression: pcwalton #9 / sebbbi #11 ------------------------------

#[test]
fn regression_alloc_size_exceeding_512_on_fresh_allocator() {
    // pcwalton issue #9: "Creating and then allocating the same size for
    // anything over 512 results in allocation failure." Root cause is the
    // round-up / round-down bin asymmetry: a 513-byte initial block
    // lives in bin 96 (represents 512), while alloc(513) searches from
    // bin 97 (represents 544). Our round-down fallback fixes this.
    for size in [513u32, 514, 600, 1023, 1024, 4097, 8193] {
        let mut a = Allocator::new(u64::from(size));
        let alloc = a
            .allocate(u64::from(size))
            .unwrap_or_else(|e| panic!("alloc({size}) failed: {e:?}"));
        assert_eq!(alloc.offset(), 0, "size={size}");
        assert_eq!(a.info(&alloc).size, u64::from(size), "size={size}");
    }
}

#[test]
fn regression_fractional_bin_fallback() {
    // sebbbi issue #11's scenario, with sizes for 16 classes per power
    // of two: a 69-byte block left over, then a request for exactly 69.
    // The block sits in bin 49 (represents 68), the request rounds up to
    // bin 50 (represents 72): without the fallback it is missed.
    use super::small_float::{uint_to_float_round_down as rd, uint_to_float_round_up as ru};
    assert_eq!(rd(69) + 1, ru(69), "not an asymmetry case any more");
    let mut alloc = Allocator::new(255 + 69);
    let _a = alloc.allocate(255).unwrap();
    let b = alloc
        .allocate(69)
        .unwrap_or_else(|e| panic!("b alloc: {e:?}"));
    assert_eq!(b.offset(), 255);
    assert_eq!(alloc.info(&b).size, 69);
}

// ---- alignment ---------------------------------------------------------

#[test]
fn allocate_aligned_returns_aligned_offset() {
    let mut a = Allocator::new(1 << 20);
    // Burn some bytes so the next allocation won't naturally land at 0.
    let _warmup = a.allocate(17).unwrap();
    let aligned = a.allocate_aligned(1024, 256).unwrap();
    assert_eq!(aligned.offset() % 256, 0, "not 256-aligned");
}

#[test]
fn allocate_aligned_rejects_non_pow2_alignment() {
    let mut a = Allocator::new(1024);
    assert_eq!(a.allocate_aligned(64, 3), Err(AllocError::InvalidAlignment));
}

#[test]
fn allocate_aligned_large_alignment_still_fits() {
    let mut a = Allocator::new(1 << 16);
    // 64 KB alignment: D3D12 heap granularity. Over-allocation worst
    // case is alignment - 1 = 65535 bytes, so a 1-byte alloc with 64 KB
    // alignment eats about half the allocator.
    let aligned = a
        .allocate_aligned(1, 1 << 16)
        .unwrap_or_else(|e| panic!("large alignment alloc failed: {e:?}"));
    assert_eq!(aligned.offset() % (1 << 16), 0);
}

// ---- node pool ---------------------------------------------------------

#[test]
fn max_allocs_exhaustion_surfaces_out_of_nodes() {
    let mut a = Allocator::builder(1024).max_allocations(4).build();
    // We can issue at most ~3-4 splits before the pool is exhausted.
    // Conservative check: enough allocations must eventually OOM.
    let mut live = alloc::vec::Vec::new();
    loop {
        match a.allocate(8) {
            Ok(x) => live.push(x),
            Err(AllocError::OutOfNodes | AllocError::OutOfSpace) => break,
            Err(e) => panic!("unexpected: {e:?}"),
        }
        assert!(live.len() <= 8, "never hit OutOfNodes with max_allocs=4");
    }
    assert!(!live.is_empty(), "at least one alloc must have succeeded");
}

// ---- iter_live ----------------------------------------------------------

#[test]
fn iter_live_empty_yields_nothing() {
    let a = Allocator::new(4096);
    assert_eq!(a.allocations().count(), 0);
}

#[test]
fn iter_live_sees_every_live_allocation() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(128).unwrap();
    let y = a.allocate(256).unwrap();
    let z = a.allocate(64).unwrap();

    let lives: alloc::vec::Vec<_> = a.allocations().collect();
    assert_eq!(lives.len(), 3);

    // Sizes sum correctly.
    let total: u64 = lives.iter().map(|l| l.size).sum();
    assert_eq!(total, 128 + 256 + 64);

    // Offsets match the issued Allocations.
    let mut offsets: alloc::vec::Vec<u64> = lives.iter().map(|l| l.offset).collect();
    offsets.sort_unstable();
    let mut expected = [x.offset(), y.offset(), z.offset()];
    expected.sort_unstable();
    assert_eq!(offsets, &expected[..]);

    a.free(x);
    a.free(y);
    a.free(z);
}

#[test]
fn iter_live_skips_freed_allocations() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(128).unwrap();
    let y = a.allocate(256).unwrap();
    let z = a.allocate(64).unwrap();
    a.free(y);

    let lives: alloc::vec::Vec<_> = a.allocations().collect();
    assert_eq!(lives.len(), 2);
    let total: u64 = lives.iter().map(|l| l.size).sum();
    assert_eq!(total, 128 + 64);

    a.free(x);
    a.free(z);
    assert_eq!(a.allocations().count(), 0);
}

// ---- grow ---------------------------------------------------------------

#[test]
fn grow_empty_allocator_extends_trailing_free_block() {
    let mut a = Allocator::new(1024);
    a.grow(3072).expect("grow");
    assert_eq!(a.capacity(), 4096);
    // Should now be able to allocate the full extended range.
    let x = a.allocate(4096).unwrap();
    assert_eq!(x.offset(), 0);
    a.free(x);
}

#[test]
fn grow_after_full_allocation_inserts_new_free_block() {
    let mut a = Allocator::new(1024);
    let x = a.allocate(1024).unwrap(); // everything taken
    a.grow(1024).expect("grow");
    assert_eq!(a.capacity(), 2048);
    // Previous allocation unchanged.
    assert_eq!(x.offset(), 0);
    // New allocation lands in the extended region.
    let y = a.allocate(1024).unwrap();
    assert_eq!(y.offset(), 1024);
    a.free(x);
    a.free(y);
}

#[test]
fn grow_with_trailing_free_merges_correctly() {
    let mut a = Allocator::new(1024);
    let x = a.allocate(512).unwrap();
    // 512 bytes free at the end.
    a.grow(512).expect("grow");
    assert_eq!(a.capacity(), 1536);
    a.free(x);
    // After freeing the first 512, the whole 1536 should be available.
    let y = a.allocate(1536).unwrap();
    assert_eq!(y.offset(), 0);
    a.free(y);
}

#[test]
fn grow_zero_is_noop() {
    let mut a = Allocator::new(1024);
    a.grow(0).unwrap();
    assert_eq!(a.capacity(), 1024);
}

#[test]
fn grow_past_the_quanta_limit_is_too_large() {
    // 2^31 - 1 quanta of 2 bytes, less 10 bytes: 5 quanta of room.
    let mut a = Allocator::builder((1 << 32) - 12).quantum(2).build();
    assert_eq!(a.grow(20), Err(AllocError::TooLarge));
    assert!(a.grow(10).is_ok());
    assert_eq!(a.capacity(), (1 << 32) - 2);
}

#[test]
fn grow_preserves_existing_allocations() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(512).unwrap();
    let y = a.allocate(1024).unwrap();
    let z = a.allocate(256).unwrap();

    let before_offsets = [x.offset(), y.offset(), z.offset()];
    let before_sizes = [a.info(&x).size, a.info(&y).size, a.info(&z).size];

    a.grow(4096).expect("grow");

    // Offsets + sizes unchanged.
    assert_eq!(
        [x.offset(), y.offset(), z.offset()],
        before_offsets,
        "grow must preserve offsets"
    );
    assert_eq!(
        [a.info(&x).size, a.info(&y).size, a.info(&z).size,],
        before_sizes,
        "grow must preserve sizes"
    );

    a.free(x);
    a.free(y);
    a.free(z);
    // After freeing all, entire new capacity should be available.
    assert_eq!(a.stats().free, 4096 + 4096);
}

// Note: `grow` never surfaces `OutOfNodes` under the conservative
// `allocate` pre-check: that check refuses new allocations when the
// free-node pool is empty, which in turn prevents ever reaching
// "tail is used *and* pool is exhausted". The `OutOfNodes` branch
// in `grow` is defensive coverage against future API loosening
// (e.g. a non-conservative `allocate_unchecked` variant) or direct
// post-reset manipulation. Left in place without a regression test
// because an adversarial construction would require poking at
// crate-private state.

// ---- deferred free and the allocation limit ----------------------------

#[test]
fn free_after_waits_for_retire() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(1024).unwrap();
    let y = a.allocate(1024).unwrap();
    a.free_after(x, 5);
    a.free_after(y, 7);
    assert_eq!(a.stats().pending, 2);
    assert_eq!(a.retire(4), 0);
    assert_eq!(a.retire(5), 1);
    assert_eq!(a.stats().allocations, 1);
    assert_eq!(a.retire(100), 1);
    assert_eq!(a.stats().free, 4096);
}

#[test]
fn a_value_that_goes_down_is_never_freed_early() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(64).unwrap();
    let y = a.allocate(64).unwrap();
    a.free_after(x, 10);
    a.free_after(y, 3); // treated as 10
    assert_eq!(a.retire(3), 0);
    assert_eq!(a.retire(10), 2);
}

#[test]
fn reset_drops_pending_frees() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(64).unwrap();
    a.free_after(x, 1);
    a.reset();
    assert_eq!(a.stats().pending, 0);
    assert_eq!(a.retire(1), 0);
    assert_eq!(a.stats().free, 4096);
}

#[test]
fn max_allocations_always_fit_however_fragmented() {
    let mut a = Allocator::builder(1 << 20).max_allocations(8).build();
    let v: alloc::vec::Vec<_> = (0..8).map(|_| a.allocate(64).unwrap()).collect();
    // Free every other one: four holes between live blocks.
    let mut kept = alloc::vec::Vec::new();
    for (i, x) in v.into_iter().enumerate() {
        if i % 2 == 0 { a.free(x) } else { kept.push(x) }
    }
    // Larger requests skip the holes: eight live, five free blocks.
    for _ in 0..4 {
        kept.push(a.allocate(4096).unwrap());
    }
    assert_eq!(a.stats().allocations, 8);
    assert_eq!(a.allocate(1), Err(AllocError::OutOfNodes));
    for x in kept {
        a.free(x);
    }
}

mod model {
    use alloc::vec::Vec;

    use proptest::prelude::*;

    use super::super::{AllocError, Allocation, Allocator};

    #[derive(Debug, Clone)]
    enum Op {
        Alloc(u32),
        Aligned(u32, u32),
        Free(usize),
        Grow(u32),
        FreeAfter(usize, u64),
        Retire(u64),
        Reset,
    }

    fn op() -> impl Strategy<Value = Op> {
        // Small sizes and a small pool, so bins get crowded, the node
        // pool runs out and trim has to keep padding inside.
        prop_oneof![
            8 => (1u32..600).prop_map(Op::Alloc),
            4 => (1u32..600, 0u32..9).prop_map(|(s, k)| Op::Aligned(s, 1 << k)),
            8 => any::<usize>().prop_map(Op::Free),
            1 => (1u32..300).prop_map(Op::Grow),
            3 => (any::<usize>(), 0u64..8).prop_map(|(i, d)| Op::FreeAfter(i, d)),
            2 => (0u64..8).prop_map(Op::Retire),
            1 => Just(Op::Reset),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(512))]

        /// After every operation: the structural invariants hold, and
        /// live allocations are disjoint, aligned and inside capacity.
        #[test]
        fn random_ops_keep_every_invariant(
            ops in proptest::collection::vec(op(), 1..200),
            max_allocs in 2u32..24,
            quantum_log2 in 0u32..7,
        ) {
            let quantum = 1u64 << quantum_log2;
            let mut heap = Allocator::builder(4096 * quantum)
                .quantum(quantum)
                .max_allocations(max_allocs)
                .build();
            // (handle, requested size, alignment)
            let mut live: Vec<(Allocation, u32, u32)> = Vec::new();
            // Handed to free_after: (value, offset, requested size), still
            // allocated until retired. Values relative to a clock that
            // only moves forward; the model raises them like the allocator.
            let mut pending: Vec<(u64, u64, u64)> = Vec::new();
            let (mut clock, mut pending_max) = (0u64, 0u64);
            for op in ops {
                match op {
                    Op::Alloc(s) => match heap.allocate(u64::from(s)) {
                        Ok(a) => live.push((a, s, 1)),
                        Err(AllocError::OutOfNodes) => {
                            prop_assert_eq!(heap.stats().allocations, max_allocs);
                        }
                        Err(e) => prop_assert_eq!(e, AllocError::OutOfSpace),
                    },
                    Op::Aligned(s, k) => match heap.allocate_aligned(u64::from(s), u64::from(k)) {
                        Ok(a) => live.push((a, s, k)),
                        Err(AllocError::OutOfNodes) => {
                            prop_assert_eq!(heap.stats().allocations, max_allocs);
                        }
                        Err(e) => prop_assert_eq!(e, AllocError::OutOfSpace),
                    },
                    Op::Free(i) if !live.is_empty() => {
                        let (a, _, _) = live.swap_remove(i % live.len());
                        heap.free(a);
                    }
                    Op::Grow(n) => {
                        let _ = heap.grow(u64::from(n));
                    }
                    Op::FreeAfter(i, d) if !live.is_empty() => {
                        let (a, s, _) = live.swap_remove(i % live.len());
                        // Sometimes a value below the last one, which must not
                        // free anything early.
                        let value = (clock + d).saturating_sub(2);
                        pending_max = pending_max.max(value);
                        pending.push((pending_max, a.offset(), u64::from(s)));
                        heap.free_after(a, value);
                    }
                    Op::Free(_) | Op::FreeAfter(..) => {}
                    Op::Retire(d) => {
                        clock += d;
                        let due = pending.iter().filter(|p| p.0 <= clock).count();
                        pending.retain(|p| p.0 > clock);
                        prop_assert_eq!(heap.retire(clock) as usize, due);
                    }
                    Op::Reset => {
                        // The handles die with the reset; forget them.
                        core::mem::take(&mut live).into_iter().for_each(core::mem::forget);
                        pending.clear();
                        pending_max = 0;
                        heap.reset();
                    }
                }
                heap.check_invariants();

                let mut ranges: Vec<(u64, u64)> = live
                    .iter()
                    .map(|(a, s, k)| {
                        assert_eq!(a.offset() % u64::from(*k).max(quantum), 0, "misaligned");
                        assert!(heap.info(a).size >= u64::from(*s), "allocation smaller than asked");
                        (a.offset(), a.offset() + u64::from(*s))
                    })
                    .chain(pending.iter().map(|p| (p.1, p.1 + p.2)))
                    .collect();
                ranges.sort_unstable();
                for w in ranges.windows(2) {
                    prop_assert!(w[0].1 <= w[1].0, "overlap {:?}", w);
                }
                if let Some(last) = ranges.last() {
                    prop_assert!(last.1 <= heap.capacity());
                }
            }
        }
    }
}

// ---- quanta and handles --------------------------------------------------

#[test]
fn quantum_is_the_smallest_that_covers_the_capacity() {
    assert_eq!(Allocator::new(4096).quantum(), 1);
    assert_eq!(Allocator::new((1 << 31) - 1).quantum(), 1);
    assert_eq!(Allocator::new(1 << 31).quantum(), 2);
    assert_eq!(Allocator::new(64 << 30).quantum(), 64);
}

#[test]
fn sizes_round_up_to_the_quantum_and_offsets_are_multiples() {
    let mut a = Allocator::builder(1 << 20).quantum(256).build();
    let x = a.allocate(1).unwrap();
    let y = a.allocate(257).unwrap();
    assert_eq!(a.info(&x).size, 256);
    assert_eq!(a.info(&y).size, 512);
    assert_eq!(y.offset(), 256);
    assert_eq!(a.stats().free, (1 << 20) - 768);
    a.free(x);
    a.free(y);
    assert_eq!(a.stats().free, 1 << 20);
}

#[test]
fn alignment_up_to_the_quantum_is_free() {
    let mut a = Allocator::builder(1 << 20).quantum(256).build();
    let x = a.allocate(100).unwrap();
    // Already a multiple of 256: no padding block, the next offset.
    let y = a.allocate_aligned(100, 128).unwrap();
    assert_eq!(y.offset(), 256);
    assert_eq!(a.allocations().count(), 2);
    a.free(x);
    a.free(y);
}

#[test]
fn heaps_beyond_four_gib() {
    let mut a = Allocator::new(64 << 30);
    let big = a.allocate(40 << 30).unwrap();
    let rest = a.allocate(20 << 30).unwrap();
    assert_eq!(rest.offset(), 40 << 30);
    assert_eq!(a.allocate(8 << 30), Err(AllocError::OutOfSpace));
    a.free(big);
    a.free(rest);
    assert_eq!(a.stats().free, 64 << 30);
}

#[test]
fn alignment_past_the_capacity_means_offset_zero() {
    let mut a = Allocator::new(4096);
    let x = a.allocate_aligned(64, 1 << 40).unwrap();
    assert_eq!(x.offset(), 0);
    assert_eq!(a.allocate_aligned(64, 1 << 40), Err(AllocError::OutOfSpace));
    a.free(x);
}

#[test]
fn sizes_it_cannot_hand_out() {
    let mut a = Allocator::new(4096);
    assert_eq!(a.allocate(0), Err(AllocError::ZeroSize));
    assert_eq!(a.allocate(1 << 31), Err(AllocError::TooLarge));
    assert_eq!(a.allocate(u64::MAX), Err(AllocError::TooLarge));
    assert_eq!(a.allocate_aligned(64, 3), Err(AllocError::InvalidAlignment));
}

#[test]
#[should_panic(expected = "another allocator")]
fn freeing_a_handle_from_another_allocator_panics() {
    let mut a = Allocator::new(4096);
    let mut b = Allocator::new(4096);
    let x = a.allocate(64).unwrap();
    let _y = b.allocate(64).unwrap();
    b.free(x);
}

#[test]
#[should_panic(expected = "before a reset")]
fn freeing_a_handle_from_before_a_reset_panics() {
    let mut a = Allocator::new(4096);
    let x = a.allocate(64).unwrap();
    a.reset();
    let _y = a.allocate(64).unwrap(); // reuses x's node
    a.free(x);
}

#[test]
#[should_panic(expected = "needs a quantum of at least 2")]
fn capacity_beyond_the_quantum_panics_with_the_fix() {
    let _ = Allocator::builder(1 << 31).quantum(1).build();
}

#[test]
fn errors_display() {
    extern crate std;
    use std::string::ToString;
    assert_eq!(
        AllocError::OutOfSpace.to_string(),
        "no free block is large enough"
    );
    let _: &dyn core::error::Error = &AllocError::ZeroSize;
}
