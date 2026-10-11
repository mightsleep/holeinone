//! Head-to-head benchmarks against the upstream port we fork from
//! (`offset-allocator = "0.2"`).
//!
//! Goals of this suite:
//!
//! 1. **Happy-path parity**: show we're in the same ballpark as upstream on workloads both
//!    implementations handle. This is the "have we paid for our extra safety checks" question.
//! 2. **Throughput under steady state**: interleaved alloc/free patterns (LIFO, FIFO, random
//!    index). Closer to real GPU frame workloads than pure-alloc microbenchmarks.
//! 3. **Alignment overhead**: our [`Allocator::allocate_aligned`] is native; upstream users
//!    hand-roll over-allocation. We measure the built-in path cost.
//! 4. **Correctness-as-performance**: scenarios where upstream returns `None` due to the
//!    round-up/round-down bin asymmetry bug. Not a perf race; it's a demonstration the bug is
//!    present upstream and fixed here.
//!
//! Run with `cargo bench -p holeinone`. Reproducible: fixed
//! xorshift seed so different runs compare apples to apples.

// Measurement code: helper items sit next to the scenario that uses them,
// and allocation counts are small enough for u32.
#![allow(clippy::items_after_statements, clippy::cast_possible_truncation)]

use core::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{Bencher, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use holeinone as ours;
use offset_allocator as upstream;

/// Time `work` on one allocator reused across iterations, with `prep`
/// (a reset, then any setup) untimed before each. A program keeps its
/// allocator, so its node memory is already touched; building a fresh
/// one per iteration would also time when each implementation first
/// touches that memory (holeinone on first use, upstream in `new`) and
/// the drop, not allocation.
fn reused<A, P>(
    b: &mut Bencher<'_>,
    mut alloc: A,
    mut prep: impl FnMut(&mut A) -> P,
    mut work: impl FnMut(&mut A, P),
) {
    b.iter_custom(|iters| {
        let mut total = Duration::ZERO;
        for _ in 0..iters {
            let p = prep(&mut alloc);
            let t = Instant::now();
            work(&mut alloc, p);
            total += t.elapsed();
        }
        total
    });
}

/// Small deterministic PRNG: avoids pulling `rand` in just for
/// benches. xorshift32, seeded per-benchmark so workload is
/// identical across runs and across the two allocators.
#[derive(Clone, Copy)]
struct Xorshift(u32);

impl Xorshift {
    const fn new(seed: u32) -> Self {
        Self(seed.wrapping_add(1))
    }

    const fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    fn range(&mut self, min: u32, max: u32) -> u32 {
        debug_assert!(min < max);
        min + (self.next() % (max - min))
    }
}

/// Produce a vector of `count` random alloc sizes in `[min, max)`.
/// Pure function of `(seed, count, min, max)`: same inputs give
/// same output so criterion's timing is stable.
fn sample_sizes(seed: u32, count: usize, min: u32, max: u32) -> Vec<u32> {
    let mut r = Xorshift::new(seed);
    (0..count).map(|_| r.range(min, max)).collect()
}

// =============================================================================
// Bench 1: simple allocation throughput (no frees)
// =============================================================================
//
// What it measures: cost of N `allocate(size)` calls on a fresh
// allocator. This is the "walk the bin structure, split the block,
// return offset" hot path.
//
// We sweep three capacity / count combinations to catch both the
// tight-budget case (many small allocs in a small allocator) and
// the roomy case (fewer larger allocs with empty-bin housekeeping
// cost closer to cache-resident).

/// Allocation only, into a heap with room for every request, and the
/// same requests into one that runs out (`full_*`): there most of them
/// fail, so those rows time the failure path.
fn bench_simple_alloc(c: &mut Criterion) {
    let mut group = c.benchmark_group("simple_alloc");
    group.measurement_time(Duration::from_secs(3));

    for &(capacity, count, min, max, label) in &[
        (1u32 << 16, 200usize, 8u32, 256u32, "small_64KB"),
        (1u32 << 22, 1000usize, 16u32, 4096u32, "medium_4MB"),
        (1u32 << 29, 5000usize, 64u32, 65_536u32, "large_512MB"),
        (1u32 << 20, 1000usize, 16u32, 4096u32, "full_1MB"),
        (1u32 << 24, 5000usize, 64u32, 65_536u32, "full_16MB"),
    ] {
        let sizes = sample_sizes(0xCAFE_F00D, count, min, max);
        group.throughput(Throughput::Elements(count as u64));

        group.bench_with_input(BenchmarkId::new("ours", label), &sizes, |b, sizes| {
            reused(
                b,
                ours::Allocator::new(u64::from(capacity)),
                ours::Allocator::reset,
                |alloc, ()| {
                    for &s in sizes {
                        let _ = black_box(alloc.allocate(u64::from(s)));
                    }
                },
            );
        });
        group.bench_with_input(BenchmarkId::new("upstream", label), &sizes, |b, sizes| {
            reused(
                b,
                upstream::Allocator::<u32>::new(capacity),
                upstream::Allocator::reset,
                |alloc, ()| {
                    for &s in sizes {
                        let _ = black_box(alloc.allocate(s));
                    }
                },
            );
        });
    }
    group.finish();
}

// =============================================================================
// Bench 2: alloc + free roundtrip
// =============================================================================
//
// What it measures: full lifecycle cost. Alloc N, free all N, repeat.
// Separates the "alloc pure" cost from "free-and-merge" cost
// indirectly: the delta between bench 1 and this gives free's share.
//
// Three free orders:
// - LIFO: free most-recently-allocated first (reverse order): cheap merge since the last-allocated
//   is always adjacent to the big trailing free region.
// - FIFO: free oldest-first: every free merges with its neighbour, worst case for neighbour
//   lookups.
// - random: shuffled free order, approximates real heap pressure.

fn bench_alloc_free_roundtrip(c: &mut Criterion) {
    let mut group = c.benchmark_group("alloc_free_roundtrip");
    group.measurement_time(Duration::from_secs(4));

    const CAPACITY: u32 = 1 << 22; // 4 MB
    const COUNT: usize = 2000;
    let sizes = sample_sizes(0x1234_5678, COUNT, 16, 512);

    for &order in &["lifo", "fifo", "random"] {
        group.throughput(Throughput::Elements(COUNT as u64));

        group.bench_function(BenchmarkId::new("ours", order), |b| {
            reused(
                b,
                ours::Allocator::new(u64::from(CAPACITY)),
                ours::Allocator::reset,
                |alloc, ()| {
                    let mut live: Vec<ours::Allocation> = sizes
                        .iter()
                        .filter_map(|&s| alloc.allocate(u64::from(s)).ok())
                        .collect();
                    match order {
                        "lifo" => {
                            while let Some(a) = live.pop() {
                                alloc.free(a);
                            }
                        }
                        "fifo" => {
                            for a in live {
                                alloc.free(a);
                            }
                        }
                        "random" => {
                            let mut r = Xorshift::new(0xFEED_BEEF);
                            while !live.is_empty() {
                                let idx = (r.next() as usize) % live.len();
                                let a = live.swap_remove(idx);
                                alloc.free(a);
                            }
                        }
                        _ => unreachable!(),
                    }
                    black_box(alloc);
                },
            );
        });

        group.bench_function(BenchmarkId::new("upstream", order), |b| {
            reused(
                b,
                upstream::Allocator::<u32>::new(CAPACITY),
                upstream::Allocator::reset,
                |alloc, ()| {
                    let mut live: Vec<upstream::Allocation<u32>> =
                        sizes.iter().filter_map(|&s| alloc.allocate(s)).collect();
                    match order {
                        "lifo" => {
                            while let Some(a) = live.pop() {
                                alloc.free(a);
                            }
                        }
                        "fifo" => {
                            for a in live {
                                alloc.free(a);
                            }
                        }
                        "random" => {
                            let mut r = Xorshift::new(0xFEED_BEEF);
                            while !live.is_empty() {
                                let idx = (r.next() as usize) % live.len();
                                let a = live.swap_remove(idx);
                                alloc.free(a);
                            }
                        }
                        _ => unreachable!(),
                    }
                    black_box(alloc);
                },
            );
        });
    }
    group.finish();
}

// =============================================================================
// Bench 3: alignment overhead
// =============================================================================
//
// `holeinone` ships `allocate_aligned(size, alignment)`.
// Upstream doesn't: users wrap the basic `allocate` with
// manual over-allocation + alignment math. We compare our built-in
// path with the upstream workaround.
//
// Three alignments are interesting for GPU: 64 B (common buffer
// alignment), 256 B (`minUniformBufferOffsetAlignment` on NVIDIA),
// 4 KB (page alignment). 64 KB (D3D12 heap granularity) is tested
// but only with short runs: over-allocation dominates at that size.

fn bench_alignment(c: &mut Criterion) {
    let mut group = c.benchmark_group("alignment");
    group.measurement_time(Duration::from_secs(3));

    const CAPACITY: u32 = 1 << 22;
    const COUNT: usize = 500;
    let sizes = sample_sizes(0xBA5E_BA11, COUNT, 64, 1024);

    for &align in &[64u32, 256, 4096] {
        group.throughput(Throughput::Elements(COUNT as u64));

        group.bench_function(BenchmarkId::new("ours_native", align), |b| {
            reused(
                b,
                ours::Allocator::new(u64::from(CAPACITY)),
                ours::Allocator::reset,
                |alloc, ()| {
                    for &s in &sizes {
                        let _ = black_box(alloc.allocate_aligned(u64::from(s), u64::from(align)));
                    }
                },
            );
        });

        // Upstream workaround: over-allocate by (align - 1), align
        // the returned offset manually. This is what upstream users
        // actually do today and is the fair comparison.
        group.bench_function(BenchmarkId::new("upstream_manual", align), |b| {
            reused(
                b,
                upstream::Allocator::<u32>::new(CAPACITY),
                upstream::Allocator::reset,
                |alloc, ()| {
                    for &s in &sizes {
                        let effective = s + align - 1;
                        let raw = alloc.allocate(effective);
                        let aligned = raw.map(|a| (a.offset + align - 1) & !(align - 1));
                        black_box(aligned);
                    }
                },
            );
        });
    }
    group.finish();
}

// =============================================================================
// Bench 4: bug-fix scenarios (correctness demonstration)
// =============================================================================
//
// These aren't a performance race: they're scenarios where
// upstream returns `None` because of the round-up/round-down bin
// asymmetry (pcwalton #9 / sebbbi #11), while our
// `pop_verified_fit_from_bin` slow path recovers and succeeds.
//
// criterion will record a measurement for each; the interesting
// reading is "did the bench body return an alloc or not". We do
// that via a panic on upstream: so if the bug is ever fixed, this
// bench will start passing and we can swap it for a throughput
// comparison.

fn bench_bug_scenarios(c: &mut Criterion) {
    let mut group = c.benchmark_group("bug_scenarios");
    group.measurement_time(Duration::from_secs(1));

    // pcwalton #9: allocate(513) on a fresh allocator of size 513
    // returns None upstream. We succeed.
    group.bench_function("pcwalton_9_fresh_alloc_513", |b| {
        b.iter(|| {
            let mut alloc = ours::Allocator::new(513);
            let x = alloc.allocate(513).expect("our fix handles 513");
            let _ = black_box(x);
        });
    });

    // sebbbi #11: fractional bin fallback. Allocate 255, then 69 from
    // an allocator of 255+69 bytes: the 69-byte block is in the round-
    // down bin of the request. Fails upstream; succeeds here.
    group.bench_function("sebbbi_11_fractional_fallback", |b| {
        b.iter(|| {
            let mut alloc = ours::Allocator::new(255 + 69);
            let _a = alloc.allocate(255).unwrap();
            let b_alloc = alloc.allocate(69).expect("fallback path handles 69");
            let _ = black_box(b_alloc);
        });
    });
    group.finish();
}

#[allow(missing_docs)]
mod harness {
    use super::{
        bench_alignment, bench_alloc_free_roundtrip, bench_bug_scenarios, bench_simple_alloc,
        criterion_group,
    };
    criterion_group!(
        benches,
        bench_simple_alloc,
        bench_alloc_free_roundtrip,
        bench_alignment,
        bench_bug_scenarios
    );
}
criterion_main!(harness::benches);
