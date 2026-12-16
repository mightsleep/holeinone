//! Small-float size encoding: the core of the bin selector.
//!
//! A size becomes a float with `MANTISSA_BITS` (4) bits of mantissa and
//! five of exponent. Sizes below `2^MANTISSA_BITS` map to themselves
//! (the denormals); above that the exponent is the position of the
//! highest set bit and the mantissa the bits just below it. Round-up and
//! round-down differ only in whether bits below the mantissa force a
//! mantissa increment, and `round_up(s) = round_down(s - 1) + 1`.
//!
//! Sixteen classes per power of two bound the size spread inside one
//! class at `1 / 2^MANTISSA_BITS = 6.25 %`, at any absolute size. Of the
//! 512 codes, sizes in `u32` reach 464.
//!
//! # Why 4 and not 3
//!
//! Aaltonen's allocator uses 3 bits (256 classes, a byte of bitmap per
//! exponent). The extra bit halves the part of a request's own class
//! that the search skips, and under churn at 90 % occupancy it cuts
//! failed allocations about five times (0.049 % to 0.010 %, 64 B to
//! 64 KiB blocks in 64 MiB, `examples/rd_first_churn.rs`) at the same
//! speed. The cost is 1 KiB more of bin heads. Another split only
//! changes the constant below and the `Leaf` type in `lib.rs`.
//!
//! Power-of-two sizes land on class boundaries in any split, so a
//! workload of only power-of-two sizes does not care.
//!
//! See Sebastian Aaltonen's
//! [OffsetAllocator](https://github.com/sebbbi/OffsetAllocator) for the
//! reference C++ implementation this is ported from.

pub(crate) const MANTISSA_BITS: u32 = 4;
pub(crate) const MANTISSA_VALUE: u32 = 1 << MANTISSA_BITS;
pub(crate) const MANTISSA_MASK: u32 = MANTISSA_VALUE - 1;

/// Round a size *up* to a bin index.
///
/// Used at allocation time to find the smallest bin whose minimum
/// representable size is `>= size`. If `size` doesn't land exactly on
/// a bin boundary, the fraction bits force a mantissa increment, so
/// the returned bin index represents a size strictly greater than
/// `size`: guaranteeing any block in that bin is large enough.
#[inline]
pub(crate) const fn uint_to_float_round_up(size: u32) -> u32 {
    let (bin, inexact) = uint_to_float_round_down_inexact(size);
    bin + if inexact { 1 } else { 0 }
}

/// Round a size *down* to a bin index.
///
/// Used when inserting a free block: the bin index's minimum
/// representable size is `<= size`, so the "bin >= block size"
/// invariant holds from the insert side. Allocation-time search must
/// then consult both `round_up(alloc_size)` bin (guaranteed fit) and
/// `round_down(alloc_size)` bin (probable fit, verify block size).
#[inline]
pub(crate) const fn uint_to_float_round_down(size: u32) -> u32 {
    let shift = (31 - MANTISSA_BITS).saturating_sub(size.leading_zeros());
    (shift << MANTISSA_BITS) + (size >> shift)
}

/// [`uint_to_float_round_down`] plus whether `size` lies strictly
/// inside its bin (not on the bin's minimum). One encode instead of
/// two, because `round_up(size) = round_down(size) + inexact`: adding
/// one to `(exp << M) | mantissa` carries a full mantissa into the
/// exponent exactly like the `+` in [`uint_to_float_round_up`].
/// Equivalently `round_up(s) = round_down(s - 1) + 1`.
#[inline]
pub(crate) const fn uint_to_float_round_down_inexact(size: u32) -> (u32, bool) {
    let shift = (31 - MANTISSA_BITS).saturating_sub(size.leading_zeros());
    let bin = (shift << MANTISSA_BITS) + (size >> shift);
    let inexact = size.trailing_zeros() < shift;
    (bin, inexact)
}

/// Whether `a` and `b` map to the same round-down bin, with a single `lzcnt`.
#[inline]
pub(crate) const fn same_bin(a: u32, b: u32) -> bool {
    let shift = (31 - MANTISSA_BITS).saturating_sub(a.leading_zeros());
    (a >> shift) == (b >> shift)
}

/// Inverse of [`uint_to_float_round_down`]. Given a bin index, return
/// the smallest size representable in that bin.
///
/// Useful for storage reports / diagnostics; the allocator itself
/// works entirely in bin-index space.
#[inline]
pub(crate) const fn float_to_uint(float_value: u32) -> u32 {
    let exponent = float_value >> MANTISSA_BITS;
    let mantissa = float_value & MANTISSA_MASK;
    if exponent == 0 {
        mantissa
    } else {
        (mantissa | MANTISSA_VALUE) << (exponent - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denorm_identity_on_small_sizes() {
        for s in 0..MANTISSA_VALUE {
            assert_eq!(uint_to_float_round_up(s), s);
            assert_eq!(uint_to_float_round_down(s), s);
            assert_eq!(float_to_uint(s), s);
        }
    }

    /// `round_up = round_down + inexact` and `round_up(s) = round_down(s - 1) + 1`.
    /// Exhaustive below 2^24, then every size on and around each bin
    /// boundary up to `u32::MAX` (checked exhaustively over all 2^32 once,
    /// outside the test suite).
    #[test]
    fn round_up_is_round_down_plus_inexact() {
        let check = |s: u32| {
            let (down, inexact) = uint_to_float_round_down_inexact(s);
            assert_eq!(down, uint_to_float_round_down(s), "{s}");
            assert_eq!(down + u32::from(inexact), uint_to_float_round_up(s), "{s}");
            if s > 0 {
                assert_eq!(
                    uint_to_float_round_down(s - 1) + 1,
                    uint_to_float_round_up(s),
                    "{s}"
                );
            }
        };
        (0..1 << 24).for_each(check);
        for bin in 0..=uint_to_float_round_down(u32::MAX) {
            let min = float_to_uint(bin);
            for s in [min.wrapping_sub(1), min, min.wrapping_add(1)] {
                check(s);
            }
        }
        check(u32::MAX);
    }

    #[test]
    fn round_up_never_undershoots() {
        // For any size, float_to_uint(round_up(size)) >= size. This is the
        // guarantee the allocator's fast path relies on: "search from
        // round_up bin" ensures found blocks are large enough.
        for s in 1..10_000u32 {
            let bin = uint_to_float_round_up(s);
            let min = float_to_uint(bin);
            assert!(min >= s, "round_up({s}) = bin {bin}, min size {min} < {s}");
        }
    }

    #[test]
    fn round_down_never_overshoots() {
        // round_down's guarantee is weaker: bin represents a size range
        // starting at min, and size may be anywhere in [min, next_min).
        // We just check that float_to_uint(round_down(size)) <= size.
        for s in 1..10_000u32 {
            let bin = uint_to_float_round_down(s);
            let min = float_to_uint(bin);
            assert!(
                min <= s,
                "round_down({s}) = bin {bin}, min size {min} > {s}"
            );
        }
    }

    #[test]
    fn specific_known_values() {
        // Regression pins from the upstream examples.
        // Size 513 → round_down = 96 (min 512), round_up = 97 (min 544)
        assert_eq!(uint_to_float_round_down(513), 96);
        assert_eq!(float_to_uint(96), 512);
        assert_eq!(uint_to_float_round_up(513), 97);
        assert_eq!(float_to_uint(97), 544);

        // Size 69 → round_down = 49 (min 68), round_up = 50 (min 72).
        // This is the "bin asymmetry" gap that causes pcwalton #9 /
        // sebbbi #11: the allocator has to consult bin 49 for
        // requests that round_up to 50.
        assert_eq!(uint_to_float_round_down(69), 49);
        assert_eq!(uint_to_float_round_up(69), 50);
        // The largest u32 size reaches code 463 of 512.
        assert_eq!(uint_to_float_round_down(u32::MAX), 463);
    }

    #[test]
    fn same_bin_matches_round_down() {
        let max_bin = uint_to_float_round_down(u32::MAX);
        for bin in 0..=max_bin {
            let lo = float_to_uint(bin);
            let hi = if bin < max_bin {
                float_to_uint(bin + 1) - 1
            } else {
                u32::MAX
            };
            assert!(same_bin(lo, lo), "bin {bin} lo={lo}");
            assert!(same_bin(lo, hi), "bin {bin} lo={lo} hi={hi}");
            assert!(same_bin(hi, lo), "bin {bin} hi={hi} lo={lo}");
            if lo > 0 {
                assert!(!same_bin(lo, lo - 1), "bin {bin} lo={lo}");
                assert!(!same_bin(lo - 1, lo), "bin {bin} lo={lo}");
            }
            if hi < u32::MAX {
                assert!(!same_bin(hi, hi + 1), "bin {bin} hi={hi}");
                assert!(!same_bin(lo, hi + 1), "bin {bin} lo={lo} hi={hi}");
            }
        }
    }
}
