//! Realistic GPU-allocator workload benchmarks.
//!
//! The microbenchmarks in `compare.rs` measure individual
//! operations. These benchmarks measure workload patterns a
//! Rust GPU wrapper crate (wgpu, vulkano, custom ash wrapper,
//! bevy's render backend, rend3, …) actually generates during a
//! frame. Numbers here correlate to end-user perf on the GPU side.
//!
//! Scenarios (scope references "holeinone" = `ours`,
//! "offset-allocator" = `upstream`):
//!
//! 1. **`per_frame_transient`**: 200 per-frame transients (uniform buffers + vertex scratch +
//!    push-constant staging) at Vulkan- realistic sizes. Alloc all, free all, repeat 10× per
//!    benchmark iteration. Simulates a 10-frame burst. Compares: `ours/manual` (explicit free
//!    pairs), `ours/in_flight_3` (`free_after` / `retire` with three frames in flight, as a
//!    renderer frees), `upstream/manual`.
//!
//! 2. **`asset_streaming`**: mix of 8 long-lived texture-atlas pages (1-4 MB) allocated once + 80
//!    per-frame transients (128 B-4 KB) allocated and freed each iteration. Represents a game's
//!    steady-state: fixed-cost assets + per-frame transients. Tests whether the allocator copes
//!    with mixed size classes and long-lived blocks pinning space.
//!
//! 3. **`fragmentation_torture`**: pre-warm with 500 small allocations, free a pseudo-random half,
//!    then allocate larger blocks that need to fit through the holes. Measures both throughput and
//!    success rate (how many of the larger blocks land vs. `NoSpace`). Stress test for the
//!    round-up/round-down fallback path that's a correctness fix in holeinone.
//!
//! 4. **`hot_path_aligned_mix`**: Vulkan-realistic alignments mixed per iteration: 64-byte (push
//!    constants, vertex), 256-byte (NVIDIA's minUniformBufferOffsetAlignment), 4 KB (staging ring,
//!    page alignment). Measures the native-alignment path under realistic multi-alignment pressure.
//!
//! Reproducible via xorshift32 seeded per-benchmark.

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

/// Distribution matching typical per-frame transient buffer sizes
/// in a Vulkan/wgpu app: most are small (push constants, uniforms),
/// a few are larger (vertex scratch, staging).
fn per_frame_sizes(seed: u32, count: usize) -> Vec<u32> {
    let mut r = Xorshift::new(seed);
    (0..count)
        .map(|_| {
            // Probability distribution: 40% push-constant-sized
            // (64-256 B), 40% uniform-sized (256-4096 B), 15%
            // vertex-scratch (4-64 KB), 5% staging (64-512 KB).
            let pick = r.next() % 100;
            if pick < 40 {
                r.range(64, 256)
            } else if pick < 80 {
                r.range(256, 4096)
            } else if pick < 95 {
                r.range(4 * 1024, 64 * 1024)
            } else {
                r.range(64 * 1024, 512 * 1024)
            }
        })
        .collect()
}

/// Sizes for a small number of long-lived texture-atlas pages.
fn asset_sizes(seed: u32, count: usize) -> Vec<u32> {
    let mut r = Xorshift::new(seed);
    (0..count).map(|_| r.range(1 << 20, 4 << 20)).collect() // 1-4 MB
}

// =============================================================================
// Bench 1: per_frame_transient
// =============================================================================

/// 10 rounds of (alloc 200 transients, free all 200). Three
/// implementations compared:
///
/// - `ours/manual`: explicit `Allocator::allocate` / `Allocator::free`
/// - `ours/in_flight_3`: each frame's transients go to `free_after(frame)` and come back three
///   frames later through `retire`, so up to four frames are live: what a renderer with frames in
///   flight does
/// - `upstream/manual`: offset-allocator's `Allocator::allocate` + free
fn bench_per_frame_transient(c: &mut Criterion) {
    let mut group = c.benchmark_group("per_frame_transient");
    group.measurement_time(Duration::from_secs(3));

    const CAPACITY: u32 = 16 << 20; // 16 MB: room for a frame's worth
    const PER_FRAME: usize = 200;
    const FRAMES: usize = 10;
    let sizes = per_frame_sizes(0xFACE_D00D, PER_FRAME);

    group.throughput(Throughput::Elements((PER_FRAME * FRAMES) as u64));

    group.bench_function("ours/manual", |b| {
        reused(
            b,
            ours::Allocator::builder(u64::from(CAPACITY))
                .max_allocations(4096)
                .build(),
            ours::Allocator::reset,
            |alloc, ()| {
                for _ in 0..FRAMES {
                    let mut live = Vec::with_capacity(PER_FRAME);
                    for &s in &sizes {
                        if let Ok(a) = alloc.allocate(u64::from(s)) {
                            live.push(a);
                        }
                    }
                    for a in live {
                        alloc.free(a);
                    }
                }
                black_box(alloc);
            },
        );
    });

    group.bench_function("ours/in_flight_3", |b| {
        reused(
            b,
            ours::Allocator::builder(u64::from(CAPACITY))
                .max_allocations(4096)
                .build(),
            ours::Allocator::reset,
            |alloc, ()| {
                for frame in 0..FRAMES as u64 {
                    if let Some(done) = frame.checked_sub(3) {
                        alloc.retire(done);
                    }
                    for &s in &sizes {
                        if let Ok(a) = alloc.allocate(u64::from(s)) {
                            alloc.free_after(a, frame);
                        }
                    }
                }
                alloc.retire(u64::MAX);
                black_box(alloc);
            },
        );
    });

    group.bench_function("upstream/manual", |b| {
        reused(
            b,
            upstream::Allocator::<u32>::with_max_allocs(CAPACITY, 4096),
            upstream::Allocator::reset,
            |alloc, ()| {
                for _ in 0..FRAMES {
                    let mut live = Vec::with_capacity(PER_FRAME);
                    for &s in &sizes {
                        if let Some(a) = alloc.allocate(s) {
                            live.push(a);
                        }
                    }
                    for a in live {
                        alloc.free(a);
                    }
                }
                black_box(alloc);
            },
        );
    });

    group.finish();
}

// =============================================================================
// Bench 2: asset_streaming
// =============================================================================

/// Steady-state workload: 8 long-lived 1-4 MB pages + 80 per-frame
/// transients, 10 frames. Long-lived pages allocated once pre-loop;
/// transients alloc+free per frame.
fn bench_asset_streaming(c: &mut Criterion) {
    let mut group = c.benchmark_group("asset_streaming");
    group.measurement_time(Duration::from_secs(3));

    const CAPACITY: u32 = 64 << 20; // 64 MB
    const ASSETS: usize = 8;
    const TRANSIENTS: usize = 80;
    const FRAMES: usize = 10;
    let asset_sz = asset_sizes(0xA55E_7C0D, ASSETS);
    let trans_sz = per_frame_sizes(0xB0FA_CADE, TRANSIENTS);

    group.throughput(Throughput::Elements((TRANSIENTS * FRAMES) as u64));

    group.bench_function("ours/manual", |b| {
        reused(
            b,
            ours::Allocator::builder(u64::from(CAPACITY))
                .max_allocations(4096)
                .build(),
            |alloc| {
                alloc.reset();
                asset_sz
                    .iter()
                    .filter_map(|&s| alloc.allocate(u64::from(s)).ok())
                    .collect::<Vec<_>>()
            },
            |alloc, _long_lived| {
                for _ in 0..FRAMES {
                    let mut live = Vec::with_capacity(TRANSIENTS);
                    for &s in &trans_sz {
                        if let Ok(a) = alloc.allocate(u64::from(s)) {
                            live.push(a);
                        }
                    }
                    for a in live {
                        alloc.free(a);
                    }
                }
                black_box(alloc);
            },
        );
    });

    group.bench_function("ours/in_flight_3", |b| {
        reused(
            b,
            ours::Allocator::builder(u64::from(CAPACITY))
                .max_allocations(4096)
                .build(),
            |alloc| {
                alloc.reset();
                asset_sz
                    .iter()
                    .filter_map(|&s| alloc.allocate(u64::from(s)).ok())
                    .collect::<Vec<_>>()
            },
            |alloc, _long_lived| {
                for frame in 0..FRAMES as u64 {
                    if let Some(done) = frame.checked_sub(3) {
                        alloc.retire(done);
                    }
                    for &s in &trans_sz {
                        if let Ok(a) = alloc.allocate(u64::from(s)) {
                            alloc.free_after(a, frame);
                        }
                    }
                }
                alloc.retire(u64::MAX);
                black_box(alloc);
            },
        );
    });

    group.bench_function("upstream/manual", |b| {
        reused(
            b,
            upstream::Allocator::<u32>::with_max_allocs(CAPACITY, 4096),
            |alloc| {
                alloc.reset();
                asset_sz
                    .iter()
                    .filter_map(|&s| alloc.allocate(s))
                    .collect::<Vec<_>>()
            },
            |alloc, _long_lived| {
                for _ in 0..FRAMES {
                    let mut live = Vec::with_capacity(TRANSIENTS);
                    for &s in &trans_sz {
                        if let Some(a) = alloc.allocate(s) {
                            live.push(a);
                        }
                    }
                    for a in live {
                        alloc.free(a);
                    }
                }
                black_box(alloc);
            },
        );
    });

    group.finish();
}

// =============================================================================
// Bench 3: fragmentation_torture
// =============================================================================

/// 500 small allocs → free pseudo-random 250 → 100 larger allocs
/// through the remaining holes. Measures throughput but the
/// interesting read is how many of the 100 larger allocs succeed :
/// that's the correctness benefit of our round-down fallback.
fn bench_fragmentation_torture(c: &mut Criterion) {
    let mut group = c.benchmark_group("fragmentation_torture");
    group.measurement_time(Duration::from_secs(3));

    const CAPACITY: u32 = 2 << 20; // 2 MB: tight so fragmentation matters
    const WARMUP: usize = 500;
    const LARGE: usize = 100;
    let warmup_sz = per_frame_sizes(0xFEED_FACE, WARMUP)
        .into_iter()
        .map(|s| s.min(2048)) // cap warmup to small sizes
        .collect::<Vec<_>>();
    let large_sz = (0..LARGE)
        .map(|i| 4096 + (i as u32 * 17))
        .collect::<Vec<_>>();
    let free_indices: Vec<usize> = {
        let mut r = Xorshift::new(0xDEAD_BEEF);
        let mut v: Vec<usize> = (0..WARMUP).collect();
        for i in (1..WARMUP).rev() {
            let j = (r.next() as usize) % (i + 1);
            v.swap(i, j);
        }
        v.into_iter().take(WARMUP / 2).collect()
    };

    group.throughput(Throughput::Elements(LARGE as u64));

    group.bench_function("ours", |b| {
        reused(
            b,
            ours::Allocator::builder(u64::from(CAPACITY))
                .max_allocations(WARMUP as u32 * 2)
                .build(),
            ours::Allocator::reset,
            |alloc, ()| {
                let warm: Vec<_> = warmup_sz
                    .iter()
                    .filter_map(|&s| alloc.allocate(u64::from(s)).ok())
                    .collect();
                // Free pseudo-random half.
                let mut warm_some: Vec<_> = warm.into_iter().map(Some).collect();
                for &i in &free_indices {
                    if let Some(a) = warm_some.get_mut(i).and_then(Option::take) {
                        alloc.free(a);
                    }
                }
                // Attempt large allocs.
                let mut succeeded = 0u32;
                for &s in &large_sz {
                    if alloc.allocate(u64::from(s)).is_ok() {
                        succeeded += 1;
                    }
                }
                black_box(succeeded);
            },
        );
    });

    group.bench_function("upstream", |b| {
        reused(
            b,
            upstream::Allocator::<u32>::with_max_allocs(CAPACITY, WARMUP as u32 * 2),
            upstream::Allocator::reset,
            |alloc, ()| {
                let warm: Vec<_> = warmup_sz
                    .iter()
                    .filter_map(|&s| alloc.allocate(s))
                    .collect();
                let mut warm_some: Vec<_> = warm.into_iter().map(Some).collect();
                for &i in &free_indices {
                    if let Some(a) = warm_some.get_mut(i).and_then(Option::take) {
                        alloc.free(a);
                    }
                }
                let mut succeeded = 0u32;
                for &s in &large_sz {
                    if alloc.allocate(s).is_some() {
                        succeeded += 1;
                    }
                }
                black_box(succeeded);
            },
        );
    });

    group.finish();
}

// =============================================================================
// Bench 4: hot_path_aligned_mix
// =============================================================================

/// Realistic mixed-alignment workload. 300 allocs per iteration,
/// alignments chosen from {64, 256, 4096} matching Vulkan's
/// `minUniformBufferOffsetAlignment` / page / push-constant
/// ceilings. Sizes from `per_frame_sizes` (same distribution as
/// bench 1).
fn bench_hot_path_aligned_mix(c: &mut Criterion) {
    let mut group = c.benchmark_group("hot_path_aligned_mix");
    group.measurement_time(Duration::from_secs(3));

    const CAPACITY: u32 = 16 << 20;
    const COUNT: usize = 300;
    let sizes = per_frame_sizes(0xCAFE_B0BA, COUNT);
    let alignments: Vec<u32> = {
        let mut r = Xorshift::new(0xDEAD_D157);
        (0..COUNT)
            .map(|_| match r.next() % 3 {
                0 => 64,
                1 => 256,
                _ => 4096,
            })
            .collect()
    };

    group.throughput(Throughput::Elements(COUNT as u64));

    group.bench_function("ours/native", |b| {
        reused(
            b,
            ours::Allocator::builder(u64::from(CAPACITY))
                .max_allocations(4096)
                .build(),
            ours::Allocator::reset,
            |alloc, ()| {
                let mut live = Vec::with_capacity(COUNT);
                for (&s, &a) in sizes.iter().zip(alignments.iter()) {
                    if let Ok(x) = alloc.allocate_aligned(u64::from(s), u64::from(a)) {
                        live.push(x);
                    }
                }
                for x in live {
                    alloc.free(x);
                }
                black_box(alloc);
            },
        );
    });

    group.bench_function("upstream/manual", |b| {
        reused(
            b,
            upstream::Allocator::<u32>::with_max_allocs(CAPACITY, 4096),
            upstream::Allocator::reset,
            |alloc, ()| {
                let mut live = Vec::with_capacity(COUNT);
                for (&s, &a) in sizes.iter().zip(alignments.iter()) {
                    let effective = s + a - 1;
                    if let Some(x) = alloc.allocate(effective) {
                        live.push(x);
                    }
                }
                for x in live {
                    alloc.free(x);
                }
                black_box(alloc);
            },
        );
    });

    group.finish();
}

// =============================================================================
// Bench 5: bevy_many_entities_uniform
// =============================================================================
//
// Mimics Bevy's `DynamicUniformBuffer::push_aligned` per-entity
// pattern used in `many_cubes` / `many_foxes`: N entities × one
// uniform struct each, aligned to `minUniformBufferOffsetAlignment`
// (256 B on NVIDIA/Intel, 64 B on most AMD), all packed into a
// growing per-frame buffer.
//
// At the Bevy level this lives inside a single `DynamicUniformBuffer`
// that internally does the packing. At the wgpu → gpu-allocator →
// VkDeviceMemory level, the buffer is one device-memory allocation
// that might grow across frames.
//
// Our layer (VkDeviceMemory sub-allocator) would see this as:
// - frame N: one big allocation for N×256 bytes
// - frame N+1: in-flight (triple buffering), second big allocation
// - frame N+2: third allocation
// - frame N+3: first one freed (GPU done with it), new allocation
//
// That's a **ring-buffer pattern**. We simulate 3 frames in flight,
// freeing the oldest when allocating the newest. Sizes scale with
// entity count.
//
// Two sub-scenarios:
// - `small` :  1024 entities × 256 B = 256 KB per frame
// - `large` : 16384 entities × 256 B =   4 MB per frame (many_cubes default ~160k entities → ~40 MB
//   per frame, sub-div'd across multiple GpuArrayBuffer instances)
fn bench_bevy_many_entities_uniform(c: &mut Criterion) {
    let mut group = c.benchmark_group("bevy_many_entities_uniform");
    group.measurement_time(Duration::from_secs(3));

    const CAPACITY: u32 = 64 << 20; // 64 MB
    const UNIFORM_ALIGN: u32 = 256; // NVIDIA/Intel minUniformBufferOffsetAlignment
    const FRAMES_IN_FLIGHT: usize = 3;
    const FRAMES: usize = 30; // 10 "complete cycles" at 3-in-flight

    for &(entities, label) in &[(1024u32, "small_1K"), (16_384u32, "large_16K")] {
        let frame_bytes = entities * UNIFORM_ALIGN;
        group.throughput(Throughput::Elements(FRAMES as u64));

        group.bench_with_input(
            BenchmarkId::new("ours/manual", label),
            &frame_bytes,
            |b, &frame_bytes| {
                reused(
                    b,
                    ours::Allocator::builder(u64::from(CAPACITY))
                        .max_allocations(32)
                        .build(),
                    ours::Allocator::reset,
                    |alloc, ()| {
                        let mut in_flight: std::collections::VecDeque<ours::Allocation> =
                            std::collections::VecDeque::with_capacity(FRAMES_IN_FLIGHT);
                        for _ in 0..FRAMES {
                            // Retire oldest frame once we hit the cap.
                            if in_flight.len() >= FRAMES_IN_FLIGHT
                                && let Some(old) = in_flight.pop_front()
                            {
                                alloc.free(old);
                            }
                            match alloc
                                .allocate_aligned(u64::from(frame_bytes), u64::from(UNIFORM_ALIGN))
                            {
                                Ok(a) => in_flight.push_back(a),
                                Err(e) => panic!("frame alloc failed: {e:?}"),
                            }
                        }
                        // Drain remaining.
                        while let Some(a) = in_flight.pop_front() {
                            alloc.free(a);
                        }
                        black_box(alloc);
                    },
                );
            },
        );

        group.bench_with_input(
            BenchmarkId::new("upstream/manual", label),
            &frame_bytes,
            |b, &frame_bytes| {
                reused(
                    b,
                    upstream::Allocator::<u32>::with_max_allocs(CAPACITY, 32),
                    upstream::Allocator::reset,
                    |alloc, ()| {
                        let mut in_flight: std::collections::VecDeque<upstream::Allocation<u32>> =
                            std::collections::VecDeque::with_capacity(FRAMES_IN_FLIGHT);
                        for _ in 0..FRAMES {
                            if in_flight.len() >= FRAMES_IN_FLIGHT
                                && let Some(old) = in_flight.pop_front()
                            {
                                alloc.free(old);
                            }
                            let effective = frame_bytes + UNIFORM_ALIGN - 1;
                            match alloc.allocate(effective) {
                                Some(a) => in_flight.push_back(a),
                                None => panic!("frame alloc failed"),
                            }
                        }
                        while let Some(a) = in_flight.pop_front() {
                            alloc.free(a);
                        }
                        black_box(alloc);
                    },
                );
            },
        );
    }
    group.finish();
}

#[allow(missing_docs)]
mod harness {
    use super::{
        bench_asset_streaming, bench_bevy_many_entities_uniform, bench_fragmentation_torture,
        bench_hot_path_aligned_mix, bench_per_frame_transient, criterion_group,
    };
    criterion_group!(
        benches,
        bench_per_frame_transient,
        bench_asset_streaming,
        bench_fragmentation_torture,
        bench_hot_path_aligned_mix,
        bench_bevy_many_entities_uniform
    );
}
criterion_main!(harness::benches);
