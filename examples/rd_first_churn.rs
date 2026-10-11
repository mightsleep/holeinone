//! Long churn at high occupancy: the workload behind `ROUND_DOWN_PROBE`.
//! Log-uniform sizes, allocate while below the target occupancy, else
//! free a random live allocation; a failed allocation is counted and
//! frees one. Reports the failure rate, the occupancy reached by filling
//! the final state, and ns per operation (median of 3 replays).
//!
//! Searching from `round_up` only, with 8 classes per power of two as
//! upstream, churn C failed 11.65 % of allocations and B 30.95 %. With
//! the round-down probe 0.049 % and 21.1 %; with 16 classes as well
//! 0.010 % and 19.2 %.
//!
//! `cargo run --release --example rd_first_churn`

// Measurement code: counts and sizes become f64 for rates, a log-uniform
// draw becomes u32, and the churn loop reads best with short names.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]

use std::hint::black_box;
use std::time::Instant;

use holeinone::{Allocation, Allocator};

/// xorshift64* with the sweep's seeding, so traces match it.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    const fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(n)) >> 64) as u64
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn log_uniform(&mut self, lo: u32, hi: u32) -> u32 {
        let (a, b) = (f64::from(lo).ln(), f64::from(hi).ln());
        ((a + self.unit() * (b - a)).exp() as u32).clamp(lo, hi)
    }
}

struct Churn {
    name: &'static str,
    arena: u32,
    lo: u32,
    hi: u32,
    target: f64,
    ops: usize,
}

#[derive(Clone, Copy)]
enum Op {
    Alloc(u32, u32),
    Free(u32),
}

struct Out {
    fails: u64,
    attempts: u64,
    first_fail: Option<f64>,
    fill: f64,
    trace: Vec<Op>,
    slots: usize,
}

fn run(c: &Churn, seed: u64) -> Out {
    let mut a = Allocator::new(u64::from(c.arena));
    let mut r = Rng::new(seed);
    let mut live: Vec<(u32, Allocation, u32)> = Vec::new();
    let mut used = 0u64;
    let target = (c.target * f64::from(c.arena)) as u64;
    let mut trace = Vec::with_capacity(c.ops);
    let (mut slot, mut fails, mut first) = (0u32, 0u64, None);
    let free_random = |a: &mut Allocator,
                       r: &mut Rng,
                       live: &mut Vec<(u32, Allocation, u32)>,
                       used: &mut u64,
                       trace: &mut Vec<Op>| {
        let i = r.below(live.len() as u64) as usize;
        let (sl, h, size) = live.swap_remove(i);
        *used -= u64::from(size);
        a.free(h);
        trace.push(Op::Free(sl));
    };
    for _ in 0..c.ops {
        if used < target || live.is_empty() {
            let s = r.log_uniform(c.lo, c.hi);
            trace.push(Op::Alloc(s, slot));
            if let Ok(h) = a.allocate(u64::from(s)) {
                live.push((slot, h, s));
                used += u64::from(s);
            } else {
                fails += 1;
                first.get_or_insert_with(|| used as f64 / f64::from(c.arena));
                free_random(&mut a, &mut r, &mut live, &mut used, &mut trace);
            }
            slot += 1;
        } else {
            free_random(&mut a, &mut r, &mut live, &mut used, &mut trace);
        }
    }
    // Fill the final state until the first failure (destroys it).
    let mut fr = Rng::new(seed ^ 0xD6E8_FEB8_6659_FD93);
    let mut occ = used;
    loop {
        let s = fr.log_uniform(c.lo, c.hi);
        if a.allocate(u64::from(s)).is_err() {
            break;
        }
        occ += u64::from(s);
    }
    Out {
        fails,
        attempts: u64::from(slot),
        first_fail: first,
        fill: occ as f64 / f64::from(c.arena),
        trace,
        slots: slot as usize,
    }
}

fn replay_ns(c: &Churn, trace: &[Op], slots: usize) -> f64 {
    let mut a = Allocator::new(u64::from(c.arena));
    let mut hs: Vec<Option<Allocation>> = (0..slots).map(|_| None).collect();
    let t = Instant::now();
    for &op in trace {
        match op {
            Op::Alloc(s, sl) => hs[sl as usize] = a.allocate(u64::from(s)).ok(),
            Op::Free(sl) => {
                if let Some(h) = hs[sl as usize].take() {
                    a.free(h);
                }
            }
        }
    }
    let ns = t.elapsed().as_nanos() as f64;
    black_box(&a);
    ns / trace.len() as f64
}

fn main() {
    let churns = [
        Churn {
            name: "A 256MiB 64B..4MiB 70%",
            arena: 256 << 20,
            lo: 64,
            hi: 4 << 20,
            target: 0.70,
            ops: 1_000_000,
        },
        Churn {
            name: "B 256MiB 64B..4MiB 90%",
            arena: 256 << 20,
            lo: 64,
            hi: 4 << 20,
            target: 0.90,
            ops: 1_000_000,
        },
        Churn {
            name: "C 64MiB 64B..64KiB 90%",
            arena: 64 << 20,
            lo: 64,
            hi: 64 << 10,
            target: 0.90,
            ops: 1_000_000,
        },
    ];
    for c in &churns {
        let outs: Vec<Out> = [1u64, 2, 3].iter().map(|&s| run(c, s)).collect();
        let mut ns: Vec<f64> = (0..3)
            .map(|_| replay_ns(c, &outs[0].trace, outs[0].slots))
            .collect();
        ns.sort_by(f64::total_cmp);
        let n = outs.len() as f64;
        let rate = outs
            .iter()
            .map(|o| o.fails as f64 / o.attempts as f64)
            .sum::<f64>()
            / n
            * 100.0;
        let fill = outs.iter().map(|o| o.fill).sum::<f64>() / n;
        let fails: Vec<String> = outs.iter().map(|o| o.fails.to_string()).collect();
        let first: Vec<String> = outs
            .iter()
            .map(|o| {
                o.first_fail
                    .map_or_else(|| "-".into(), |x| format!("{x:.3}"))
            })
            .collect();
        println!(
            "{:<24} fails [{}] rate {:.3}% first-fail [{}] fill-to-fail {:.3} ns/op {:.1}",
            c.name,
            fails.join(" "),
            rate,
            first.join(" "),
            fill,
            ns[1],
        );
    }
}
