//! An O(1) offset sub-allocator.
//!
//! Hands out byte ranges of a contiguous space you own: a GPU buffer, a
//! `VkDeviceMemory` block, an `ID3D12Heap`, a file. It never touches
//! that memory, it only does the bookkeeping. Allocation and free are a
//! couple of bit searches and pointer updates, with no search through
//! lists.
//!
//! ```
//! use holeinone::Allocator;
//!
//! let mut heap = Allocator::new(64 << 20);
//!
//! let vertices = heap.allocate(3 << 20)?;
//! let uniforms = heap.allocate_aligned(4096, 256)?;
//! assert_eq!(vertices.offset(), 0);
//! assert_eq!(uniforms.offset() % 256, 0);
//!
//! heap.free(vertices);
//! heap.free(uniforms);
//! assert_eq!(heap.stats().free, heap.capacity());
//! # Ok::<(), holeinone::AllocError>(())
//! ```
//!
//! # Quanta
//!
//! Inside, offsets and sizes are counted in quanta of a power-of-two
//! number of bytes, which keeps the metadata at 24 bytes per allocation
//! for any capacity. [`Allocator::new`] picks the smallest quantum that
//! covers the capacity: one byte up to 2 GiB, 2 bytes up to 4 GiB, and
//! so on. A larger quantum, set with [`Builder::quantum`], rounds every
//! allocation up to a multiple of it and every offset is a multiple of
//! it; GPU resources are aligned to 16 to 256 bytes or more anyway.
//!
//! ```
//! use holeinone::Allocator;
//!
//! // One buffer for all geometry, 64 GiB, offsets in 256-byte units.
//! let mut geometry = Allocator::builder(64 << 30).quantum(256).build();
//! let mesh = geometry.allocate(1000)?;
//! assert_eq!(geometry.info(&mesh).size, 1024);
//! # geometry.free(mesh);
//! # Ok::<(), holeinone::AllocError>(())
//! ```
//!
//! # Credits
//!
//! Algorithm: Sebastian Aaltonen's
//! [`OffsetAllocator`](https://github.com/sebbbi/OffsetAllocator) (2023).
//!
//! Rust port that this crate forks from: Patrick Walton's
//! [`offset-allocator`](https://github.com/pcwalton/offset-allocator).
//!
//! Changes on top of the port:
//! - Round-up / round-down bin asymmetry (pcwalton #9 / sebbbi #11). The search starts at the
//!   request's own round-down bin and checks up to four of its blocks before moving up, so a block
//!   that fits is not skipped just because it shares a bin with smaller ones.
//! - Sixteen size classes per power of two instead of eight (see `small_float`). With the asymmetry
//!   fix, failed allocations under churn at 90 % occupancy drop from 11.65 % to 0.010 %
//!   (`examples/rd_first_churn.rs`).
//! - Doubly linked bin lists: freeing is O(1) also when a bin holds many blocks.
//! - The free-node stack lives in the unused nodes, nodes are taken on demand, `reset` is O(1).
//! - Cutting in place: when the rest of a block stays in its size class, the free node keeps it and
//!   no list or bitmap is touched.
//! - Aligned allocations give their padding back.
//! - `free_after` / `retire`: frees once the GPU has reached a fence or timeline value, the way a
//!   renderer with frames in flight has to.
//! - `max_allocations(n)` guarantees n live allocations: `2n + 1` nodes cover any fragmentation.
//! - Byte sizes in `u64` with an internal quantum, so capacity is not limited to `u32`.
//! - Handles are moved, not copied, and know their allocator: freeing one twice does not compile,
//!   freeing one from another allocator or from before a reset panics.
//! - Allocation tracking off-by-one in `max_allocs` accounting (sebbbi #3).

#![no_std]
#![deny(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;
use core::sync::atomic::{AtomicU32, Ordering};

mod small_float;

// =============================================================================
// Bin shape
// =============================================================================

// A bin index is `(exponent << MANTISSA_BITS) | mantissa`. The bitmap has
// the same shape: one `u32` with a bit per exponent, and under each
// exponent one `Leaf` with a bit per mantissa value.
type Leaf = u16;
const NUM_TOP_BINS: usize = 32;
const BINS_PER_LEAF: usize = 1 << small_float::MANTISSA_BITS;
const TOP_BINS_INDEX_SHIFT: u32 = small_float::MANTISSA_BITS;
const LEAF_BINS_INDEX_MASK: u32 = small_float::MANTISSA_MASK;
const NUM_LEAF_BINS: usize = NUM_TOP_BINS * BINS_PER_LEAF;
const _: () = assert!(Leaf::BITS as usize == BINS_PER_LEAF);
// The largest `u32` size has exponent `31 - MANTISSA_BITS + 1`.
const _: () = assert!(((32 - small_float::MANTISSA_BITS) as usize) < NUM_TOP_BINS);

/// How many blocks of the request's own round-down bin
/// [`Allocator::allocate`] inspects before searching above it. Measured
/// on log-uniform churn at 90 % occupancy (`examples/rd_first_churn.rs`):
/// with 16 classes per power of two, 1 leaves twice the failures of 4
/// (0.021 % against 0.010 % on 64 B to 64 KiB blocks), beyond 4 the gain
/// is in the noise.
const ROUND_DOWN_PROBE: u32 = 4;

/// Largest capacity and largest single allocation, in quanta: the top
/// bit of a node's size marks it used.
const MAX_QUANTA: u32 = (1 << 31) - 1;

// =============================================================================
// Errors
// =============================================================================

/// Why an allocation failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum AllocError {
    /// No free block is large enough.
    OutOfSpace,
    /// [`Builder::max_allocations`] allocations are live.
    OutOfNodes,
    /// The requested size is zero.
    ZeroSize,
    /// The requested size is above the largest single allocation,
    /// `quantum × (2³¹ − 1)` bytes.
    TooLarge,
    /// The alignment is not a power of two.
    InvalidAlignment,
}

impl fmt::Display for AllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OutOfSpace => "no free block is large enough",
            Self::OutOfNodes => "the maximum number of live allocations is reached",
            Self::ZeroSize => "allocation of zero bytes",
            Self::TooLarge => "allocation larger than the allocator can address",
            Self::InvalidAlignment => "alignment is not a power of two",
        })
    }
}

impl core::error::Error for AllocError {}

// =============================================================================
// Public API types
// =============================================================================

/// Default for [`Builder::max_allocations`].
pub const DEFAULT_MAX_ALLOCATIONS: u32 = 128 * 1024;

/// Every allocator and every reset of one gets a new owner id, which
/// its handles carry: freeing a handle from another allocator, or from
/// before a reset, is caught instead of freeing whatever its node holds
/// now.
static NEXT_OWNER: AtomicU32 = AtomicU32::new(1);

fn next_owner() -> u32 {
    NEXT_OWNER.fetch_add(1, Ordering::Relaxed)
}

/// A live allocation. Pass it back to [`Allocator::free`].
///
/// Neither `Clone` nor `Copy`: [`Allocator::free`] takes it by value,
/// so a range cannot be freed twice through copies of one handle.
///
/// ```compile_fail,E0382
/// # use holeinone::Allocator;
/// let mut heap = Allocator::new(4096);
/// let a = heap.allocate(64).unwrap();
/// heap.free(a);
/// heap.free(a); // use of moved value
/// ```
///
/// Dropping one without freeing it leaks its range until
/// [`Allocator::reset`]. 16 bytes, and `Option<Allocation>` too.
#[must_use = "dropping an Allocation leaks its range; pass it to Allocator::free"]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Allocation {
    offset: u64,
    // 1-based, so `Option<Allocation>` takes the `NonZeroU32` niche.
    node: NonZeroU32,
    owner: u32,
}

impl Allocation {
    /// Byte offset of the allocation.
    #[must_use]
    #[inline]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// An id for the allocation that stays the same while it lives, for
    /// keying side tables. Freed ids are reused.
    #[must_use]
    #[inline]
    pub const fn id(&self) -> AllocationId {
        AllocationId(self.node)
    }
}

/// Identifies a live allocation; see [`Allocation::id`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocationId(NonZeroU32);

/// Where an allocation is and how large it is: [`Allocator::info`],
/// [`Allocator::allocations`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AllocationInfo {
    /// The allocation's id, as [`Allocation::id`] returns it.
    pub id: AllocationId,
    /// Byte offset.
    pub offset: u64,
    /// Size in bytes: the request rounded up to the quantum, or more for
    /// an aligned allocation whose padding found no spare node.
    pub size: u64,
}

impl AllocationInfo {
    /// The byte range `offset..offset + size`.
    #[must_use]
    pub const fn range(&self) -> core::ops::Range<u64> {
        self.offset..self.offset + self.size
    }
}

/// Occupancy of an allocator: [`Allocator::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Stats {
    /// Free bytes in total.
    pub free: u64,
    /// A lower bound on the largest free block: an allocation of this
    /// size succeeds (nodes permitting). The block itself can be up to a
    /// sixteenth larger.
    pub largest_free: u64,
    /// Live allocations, including those waiting in
    /// [`Allocator::free_after`].
    pub allocations: u32,
    /// Allocations waiting for [`Allocator::retire`].
    pub pending: u32,
}

/// Configures an [`Allocator`]; see [`Allocator::builder`].
#[derive(Clone, Copy, Debug)]
#[must_use = "a Builder does nothing until build() is called"]
pub struct Builder {
    capacity: u64,
    quantum: Option<u64>,
    max_allocations: u32,
}

impl Builder {
    /// The unit of every offset and size, a power of two. Default: the
    /// smallest that covers the capacity, see the crate docs. Capacity
    /// is rounded down to a multiple of the quantum.
    pub const fn quantum(mut self, bytes: u64) -> Self {
        self.quantum = Some(bytes);
        self
    }

    /// The most live allocations. That many always fit as far as
    /// metadata goes, however fragmented the space: a free block never
    /// borders another, so `2n + 1` nodes of 24 bytes cover every case.
    /// They are reserved as address space up front and touched only when
    /// first used. At most 2³¹ − 1. Default: [`DEFAULT_MAX_ALLOCATIONS`].
    pub const fn max_allocations(mut self, n: u32) -> Self {
        self.max_allocations = n;
        self
    }

    /// The allocator, empty.
    ///
    /// # Panics
    ///
    /// If the capacity is zero, `max_allocations` out of range, if the quantum is
    /// not a power of two, or if the capacity is more than
    /// `quantum × (2³¹ − 1)` bytes. These are configuration mistakes,
    /// caught where they are made.
    #[must_use]
    pub fn build(self) -> Allocator {
        assert!(self.capacity > 0, "allocator capacity must be non-zero");
        assert!(
            (1..=(1 << 31) - 1).contains(&self.max_allocations),
            "max_allocations must be between 1 and 2^31 - 1, got {}",
            self.max_allocations
        );
        let quantum = self.quantum.unwrap_or_else(|| {
            // Smallest power of two with capacity / quantum <= MAX_QUANTA.
            let need = self.capacity.div_ceil(u64::from(MAX_QUANTA));
            need.next_power_of_two()
        });
        assert!(
            quantum.is_power_of_two(),
            "quantum must be a power of two, got {quantum}"
        );
        let shift = quantum.trailing_zeros();
        let quanta = self.capacity >> shift;
        assert!(
            quanta <= u64::from(MAX_QUANTA),
            "capacity {} needs a quantum of at least {} bytes, got {quantum}",
            self.capacity,
            self.capacity
                .div_ceil(u64::from(MAX_QUANTA))
                .next_power_of_two(),
        );
        assert!(
            quanta > 0,
            "capacity {} is smaller than the quantum {quantum}",
            self.capacity
        );
        #[allow(clippy::cast_possible_truncation)] // checked above
        Allocator::with_shape(quanta as u32, shift, self.max_allocations)
    }
}

// =============================================================================
// Allocator
// =============================================================================

/// An O(1) offset sub-allocator over `capacity` bytes; see the crate docs.
///
/// There is no memory inside: it hands out offsets into whatever you are
/// dividing up, a GPU buffer, a heap, a file.
pub struct Allocator {
    // Everything below is in quanta of `1 << quantum_shift` bytes.
    size: u32,
    quantum_shift: u32,
    // Stamped into every handle; changes on reset. See `NEXT_OWNER`.
    owner: u32,
    // Live allocations allowed, and the nodes that guarantees: a free
    // block never borders another, so there are at most `live + 1` of
    // them and `2 * max_allocs + 1` nodes always suffice.
    max_allocs: u32,
    max_nodes: u32,
    free_storage: u32,

    // Two-level bitmask: used_bins_top bit `i` is set iff any leaf
    // bin under top bin `i` has a live free block. used_bins[i] is
    // the mask for leaf bins under top bin `i`.
    used_bins_top: u32,
    used_bins: [Leaf; NUM_TOP_BINS],

    // For each leaf bin, the head of a doubly-linked list of
    // free-block nodes (by node index).
    bin_indices: [Option<NonZeroU32>; NUM_LEAF_BINS],

    // Every node ever handed out, `nodes[0]` a sentinel so the
    // 1-based Allocation::node NonZero niche works. Capacity for
    // `max_nodes + 1` is reserved up front and never reallocated;
    // the length grows on demand, so untouched pages stay
    // uncommitted and metadata follows the peak live count.
    nodes: Vec<Node>,
    // Nodes in no bin and no allocation form a stack threaded
    // through their own `bin_list_next`. When it is empty a new
    // node comes from the end of `nodes`.
    free_node_head: Option<NonZeroU32>,
    // Nodes currently in a bin or an allocation.
    nodes_in_use: u32,
    // The block that ends at `size`: the last one in address order.
    tail: NonZeroU32,
    // Count of in-use (issued-but-not-freed) allocations.
    live_allocs: u32,
    // `free_after` handles waiting for `retire`, in submission order, with
    // the largest value seen so far: values that go down are raised to
    // it, so nothing is ever freed early and the queue stays sorted.
    pending: VecDeque<(u64, NonZeroU32)>,
    pending_max: u64,
}

/// High bit of `size_and_used` marks a node as in-use (an issued
/// [`Allocation`]) vs free (a block sitting in a bin's free list).
///
/// It limits a block, and so the capacity, to 2³¹ − 1 quanta
/// ([`MAX_QUANTA`]); the builder picks the quantum to fit.
const USED_FLAG: u32 = 1 << 31;
const SIZE_MASK: u32 = !USED_FLAG;

/// Bookkeeping record for one range: either free and sitting in a
/// bin's list, or issued as part of an [`Allocation`]. 24 bytes.
///
/// Fields are ordered by access pattern: the allocate hot path
/// touches `data_offset`, `size_and_used`, the bin links first
/// (locating + splitting a free block). The free hot path then
/// touches `neighbor_prev` / `neighbor_next` (merge).
///
/// Bin lists are doubly linked, so taking a block out of the middle
/// of one (a neighbour absorbed on free) is O(1). A singly linked
/// list saves 4 bytes per node but walks the bin to find the
/// predecessor, and a bin can hold any number of blocks: freeing
/// every other one of n equal blocks, then the rest, is O(n²).
/// The 4 bytes are paid for by the free-node stack living in the
/// nodes themselves instead of a separate `Vec<u32>`.
#[derive(Clone, Copy, Debug, Default)]
struct Node {
    data_offset: u32,
    /// Low 31 bits: size. High bit: `USED_FLAG`.
    size_and_used: u32,
    bin_list_next: Option<NonZeroU32>,
    bin_list_prev: Option<NonZeroU32>,
    neighbor_next: Option<NonZeroU32>,
    neighbor_prev: Option<NonZeroU32>,
}

const _: () = assert!(size_of::<Node>() == 24);

impl Node {
    #[inline]
    const fn data_size(&self) -> u32 {
        self.size_and_used & SIZE_MASK
    }

    #[inline]
    const fn is_used(&self) -> bool {
        (self.size_and_used & USED_FLAG) != 0
    }

    #[inline]
    fn set_size(&mut self, size: u32) {
        debug_assert!(size <= SIZE_MASK, "data_size exceeds 2^31 limit");
        self.size_and_used = (self.size_and_used & USED_FLAG) | size;
    }

    #[inline]
    const fn set_used(&mut self, used: bool) {
        if used {
            self.size_and_used |= USED_FLAG;
        } else {
            self.size_and_used &= SIZE_MASK;
        }
    }
}

impl Allocator {
    /// An empty allocator over `capacity` bytes, with the smallest
    /// quantum that covers it (one byte up to 2 GiB) and
    /// room for [`DEFAULT_MAX_ALLOCATIONS`] live allocations.
    /// [`Allocator::builder`] sets either explicitly.
    ///
    /// # Panics
    ///
    /// If `capacity` is zero.
    #[must_use]
    pub fn new(capacity: u64) -> Self {
        Self::builder(capacity).build()
    }

    /// Configure an allocator over `capacity` bytes.
    ///
    /// ```
    /// let heap = holeinone::Allocator::builder(1 << 30)
    ///     .quantum(256)
    ///     .max_allocations(1 << 20)
    ///     .build();
    /// assert_eq!(heap.quantum(), 256);
    /// ```
    pub const fn builder(capacity: u64) -> Builder {
        Builder {
            capacity,
            quantum: None,
            max_allocations: DEFAULT_MAX_ALLOCATIONS,
        }
    }

    fn with_shape(size: u32, quantum_shift: u32, max_allocs: u32) -> Self {
        let mut this = Self {
            size,
            quantum_shift,
            owner: 0,
            max_allocs,
            max_nodes: 2 * max_allocs + 1,
            free_storage: 0,
            used_bins_top: 0,
            used_bins: [0; NUM_TOP_BINS],
            bin_indices: [None; NUM_LEAF_BINS],
            // Node 0 is the sentinel, so max_nodes + 1.
            nodes: Vec::with_capacity(2 * max_allocs as usize + 2),
            free_node_head: None,
            nodes_in_use: 0,
            tail: NonZeroU32::MIN,
            live_allocs: 0,
            pending: VecDeque::new(),
            pending_max: 0,
        };
        this.reset();
        this
    }

    /// Free every allocation at once.
    ///
    /// O(1) apart from clearing the bin heads: nodes are not visited,
    /// the pool simply starts over from the first one. Handles issued
    /// before stop being valid: [`Self::free`] panics on them rather
    /// than free whatever their node holds now. Drop them, or
    /// [`core::mem::forget`] them, which costs nothing.
    pub fn reset(&mut self) {
        self.owner = next_owner();
        self.free_storage = 0;
        self.used_bins_top = 0;
        self.used_bins = [0; NUM_TOP_BINS];
        self.bin_indices = [None; NUM_LEAF_BINS];
        self.live_allocs = 0;
        self.pending.clear();
        self.pending_max = 0;

        self.nodes.clear();
        self.nodes.push(Node::default());
        self.free_node_head = None;
        self.nodes_in_use = 0;

        // Seed: the entire range as one free block.
        self.tail = self.insert_node_into_bin(self.size, 0);
    }

    /// Nodes that can still be taken. At least two while fewer than
    /// `max_allocs` allocations live, enough for any split.
    #[inline]
    const fn spare_nodes(&self) -> u32 {
        self.max_nodes - self.nodes_in_use
    }

    /// Store `node` in a free slot: the top of the free-node stack,
    /// else the next never-used one. Written once, in place. The
    /// caller has checked [`Self::spare_nodes`].
    #[inline]
    fn take_node(&mut self, node: Node) -> NonZeroU32 {
        debug_assert!(self.spare_nodes() > 0, "free-node pool empty");
        self.nodes_in_use += 1;
        if let Some(head) = self.free_node_head {
            let slot = &mut self.nodes[head.get() as usize];
            self.free_node_head = slot.bin_list_next;
            *slot = node;
            head
        } else {
            // `nodes.len() <= max_nodes + 1 <= u32::MAX`, and >= 1
            // for the sentinel.
            #[allow(clippy::cast_possible_truncation)]
            let idx = NonZeroU32::new(self.nodes.len() as u32).unwrap_or(NonZeroU32::MIN);
            self.nodes.push(node);
            idx
        }
    }

    /// Push a node no block uses any more onto the free-node stack.
    /// Its size goes to zero and its used flag off, so [`Self::iter_live`]
    /// skips it.
    #[inline]
    fn return_node(&mut self, node_idx: NonZeroU32) {
        self.nodes_in_use -= 1;
        self.nodes[node_idx.get() as usize] = Node {
            bin_list_next: self.free_node_head,
            ..Node::default()
        };
        self.free_node_head = Some(node_idx);
    }

    /// [`Self::allocate`] in quanta; `size` is non-zero.
    #[inline]
    fn allocate_quanta(&mut self, size: u32) -> Result<Issued, AllocError> {
        if self.live_allocs == self.max_allocs {
            return cold_err(AllocError::OutOfNodes);
        }
        debug_assert!(self.spare_nodes() >= 2);

        // Every block in a bin `>= round_up(size)` fits: round_up is the
        // smallest bin whose minimum representable size is >= the
        // request. But a size that is not on a bin boundary also has
        // fitting blocks in its own round-down bin (up to 1/16 above
        // `size`), and searching only from round_up skips them until
        // every larger bin is empty. Under high occupancy that skipped
        // range is most of the fragmentation.
        //
        // So the bitmap search asks for the successor-or-equal of the
        // round-down bin instead of the strict successor
        // (`round_up = round_down + inexact`). A hit at round_up or above
        // is exactly what the plain search would find, so when the
        // round-down bin is empty this costs nothing: one encode, one
        // bitmap search, one pop, one split. A hit in the round-down bin
        // itself goes out of line to a bounded verification.
        let (round_down_bin, inexact) = small_float::uint_to_float_round_down_inexact(size);
        let round_up_bin = round_down_bin + u32::from(inexact);
        let node_index = match self.first_nonempty_bin_from(round_down_bin) {
            Some(bin) if bin >= round_up_bin => {
                if let Some(issued) = self.split_in_place(bin, size) {
                    return Ok(issued);
                }
                self.pop_head_from_bin(bin as usize)
            }
            Some(_) => self.probe_round_down_bin(round_down_bin, size),
            // Nothing at or above the round-down bin: no block is large
            // enough, and no list needs walking to know it.
            None => return cold_err(AllocError::OutOfSpace),
        };
        node_index.map_or_else(
            || cold_err(AllocError::OutOfSpace),
            |node_index| Ok(self.split_and_issue(node_index, size)),
        )
    }

    /// The round-down bin of an inexact size is non-empty: verify up to
    /// [`ROUND_DOWN_PROBE`] of its blocks, else resume the plain search
    /// at `round_down_bin + 1`, else walk the whole bin. Out of line so the common path in
    /// [`Self::allocate`] keeps its shape.
    #[inline(never)]
    fn probe_round_down_bin(&mut self, round_down_bin: u32, size: u32) -> Option<NonZeroU32> {
        self.pop_verified_fit_from_bin(round_down_bin, size, ROUND_DOWN_PROBE)
            .or_else(|| self.pop_best_fit_from_bin(round_down_bin + 1))
            // Everything above is empty: the whole round-down bin is the
            // last chance (pcwalton #9 / sebbbi #11). A fresh allocator
            // asked for its whole capacity ends up here.
            .or_else(|| self.pop_verified_fit_from_bin(round_down_bin, size, u32::MAX))
    }

    /// [`Self::allocate_aligned`] in quanta; `size` is non-zero and
    /// `alignment` a power of two above one.
    ///
    /// Inlined into the public wrapper: as a call of its own it cost
    /// 42 more instructions per aligned allocation (perf stat).
    #[inline]
    fn allocate_aligned_quanta(&mut self, size: u32, alignment: u32) -> Result<Issued, AllocError> {
        if self.live_allocs == self.max_allocs {
            return cold_err(AllocError::OutOfNodes);
        }
        debug_assert!(self.spare_nodes() >= 2);

        // First a block from the smallest non-empty class that fits the
        // size, if the padding to the next aligned offset still leaves
        // room: the same choice as for an unaligned request, and an
        // aligned block costs nothing extra. Up to ROUND_DOWN_PROBE
        // blocks are looked at in place and only the one used leaves
        // the list. The class can be full of padding given back by
        // earlier aligned allocations, blocks that fit the size but
        // never the alignment; taking each out and putting it back
        // cost more than the allocation itself.
        let round_up_bin = small_float::uint_to_float_round_up(size);
        if let Some(bin) = self.first_nonempty_bin_from(round_up_bin) {
            let mut cur = self.bin_indices[bin as usize];
            for _ in 0..ROUND_DOWN_PROBE {
                let Some(node_idx) = cur else { break };
                let node = self.nodes[node_idx.get() as usize];
                let start = node.data_offset;
                let padding = start.wrapping_neg() & (alignment - 1);
                if u64::from(padding) + u64::from(size) <= u64::from(node.data_size()) {
                    // The rest stays in this bin: cut in place.
                    let rest = node.data_size() - padding - size;
                    if rest >= small_float::float_to_uint(bin) {
                        return Ok(self.carve_in_place(node_idx, start + padding, size));
                    }
                    // The head comes off without recomputing its bin.
                    if node.bin_list_prev.is_none() {
                        self.pop_head_from_bin(bin as usize);
                    } else {
                        self.unlink_from_bin(node_idx);
                    }
                    self.nodes[node_idx.get() as usize].set_used(true);
                    self.live_allocs += 1;
                    return Ok(self.trim(node_idx, start + padding, size));
                }
                cur = node.bin_list_next;
            }
        }

        // Otherwise any block with room for the worst-case padding, cut
        // in three at once: padding, allocation, rest. Going through
        // `allocate` would split off the rest and then merge the slack
        // back into it, five list operations where three do.
        let padded = size
            .checked_add(alignment - 1)
            .ok_or(AllocError::OutOfSpace)?;
        let (round_down_bin, inexact) = small_float::uint_to_float_round_down_inexact(padded);
        let node_idx = self
            .pop_best_fit_from_bin(round_down_bin + u32::from(inexact))
            .or_else(|| {
                inexact
                    .then(|| self.pop_verified_fit_from_bin(round_down_bin, padded, u32::MAX))
                    .flatten()
            })
            .ok_or(AllocError::OutOfSpace)?;
        let at = align_up(self.nodes[node_idx.get() as usize].data_offset, alignment);
        self.nodes[node_idx.get() as usize].set_used(true);
        self.live_allocs += 1;
        Ok(self.trim(node_idx, at, size))
    }

    /// `node_idx` was a free block, just taken out of its bin and
    /// marked used, covering `[lo, hi)` around `[at, at + size)`. Cut it
    /// in three: the slack on either side becomes a free block of its
    /// own. A free block never borders another, so both neighbours are
    /// in use and there is nothing to merge with. A side whose slack
    /// finds no spare node stays inside the allocation.
    fn trim(&mut self, node_idx: NonZeroU32, at: u32, size: u32) -> Issued {
        let ni = node_idx.get() as usize;
        let node = self.nodes[ni];
        let (mut lo, mut hi) = (node.data_offset, node.data_offset + node.data_size());
        debug_assert!(
            node.neighbor_prev
                .is_none_or(|p| self.nodes[p.get() as usize].is_used())
        );
        debug_assert!(
            node.neighbor_next
                .is_none_or(|n| self.nodes[n.get() as usize].is_used())
        );

        if at > lo && self.spare_nodes() > 0 {
            let f = self.insert_node_into_bin(at - lo, lo);
            self.nodes[f.get() as usize].neighbor_prev = node.neighbor_prev;
            self.nodes[f.get() as usize].neighbor_next = Some(node_idx);
            self.nodes[ni].neighbor_prev = Some(f);
            if let Some(p) = node.neighbor_prev {
                self.nodes[p.get() as usize].neighbor_next = Some(f);
            }
            lo = at;
        }

        let end = at + size;
        if hi > end && self.spare_nodes() > 0 {
            let b = self.insert_node_into_bin(hi - end, end);
            self.nodes[b.get() as usize].neighbor_prev = Some(node_idx);
            self.nodes[b.get() as usize].neighbor_next = node.neighbor_next;
            self.nodes[ni].neighbor_next = Some(b);
            match node.neighbor_next {
                Some(n) => self.nodes[n.get() as usize].neighbor_prev = Some(b),
                None => self.tail = b,
            }
            hi = end;
        }

        self.nodes[ni].data_offset = lo;
        self.nodes[ni].set_size(hi - lo);
        Issued {
            offset: at,
            node: node_idx,
        }
    }

    /// Free the used block `node_index`, merging it with free neighbours.
    fn free_node(&mut self, node_index: NonZeroU32) {
        let ni = node_index.get() as usize;
        let node = self.nodes[ni];
        debug_assert!(node.is_used());

        let mut offset = node.data_offset;
        let mut size = node.data_size();
        let prev_free = node
            .neighbor_prev
            .filter(|&p| !self.nodes[p.get() as usize].is_used());
        let next_free = node
            .neighbor_next
            .filter(|&n| !self.nodes[n.get() as usize].is_used());

        // Coalesce in place when a single free neighbour absorbs us and
        // stays in its own size class: no bin list or bitmap write.
        match (prev_free, next_free) {
            (None, Some(next_idx)) => {
                let nxi = next_idx.get() as usize;
                let merged = self.nodes[nxi].data_size() + size;
                if small_float::same_bin(self.nodes[nxi].data_size(), merged) {
                    self.nodes[nxi].data_offset = offset;
                    self.nodes[nxi].set_size(merged);
                    self.nodes[nxi].neighbor_prev = node.neighbor_prev;
                    if let Some(p) = node.neighbor_prev {
                        self.nodes[p.get() as usize].neighbor_next = Some(next_idx);
                    }
                    self.free_storage += size;
                    self.live_allocs -= 1;
                    self.return_node(node_index);
                    return;
                }
            }
            (Some(prev_idx), None) => {
                let pi = prev_idx.get() as usize;
                let merged = self.nodes[pi].data_size() + size;
                if small_float::same_bin(self.nodes[pi].data_size(), merged) {
                    self.nodes[pi].set_size(merged);
                    self.nodes[pi].neighbor_next = node.neighbor_next;
                    match node.neighbor_next {
                        Some(n) => self.nodes[n.get() as usize].neighbor_prev = Some(prev_idx),
                        None => self.tail = prev_idx,
                    }
                    self.free_storage += size;
                    self.live_allocs -= 1;
                    self.return_node(node_index);
                    return;
                }
            }
            _ => {}
        }

        // Merge with prev neighbour if free. `remove_node_from_bin`
        // returns the absorbed slot to the free-node pool.
        if let Some(prev_idx) = prev_free {
            let prev = self.nodes[prev_idx.get() as usize];
            offset = prev.data_offset;
            size += prev.data_size();
            self.remove_node_from_bin(prev_idx);
            self.nodes[ni].neighbor_prev = prev.neighbor_prev;
            // Rewire prev's prev (if any) to point at us.
            if let Some(pp) = prev.neighbor_prev {
                self.nodes[pp.get() as usize].neighbor_next = Some(node_index);
            }
        }

        // Merge with next neighbour if free.
        if let Some(next_idx) = next_free {
            let next = self.nodes[next_idx.get() as usize];
            size += next.data_size();
            self.remove_node_from_bin(next_idx);
            self.nodes[ni].neighbor_next = next.neighbor_next;
            // Rewire next's next to point at us; without one we are the tail now.
            match next.neighbor_next {
                Some(nn) => self.nodes[nn.get() as usize].neighbor_prev = Some(node_index),
                None => self.tail = node_index,
            }
        }

        // Re-purpose our node slot as the merged free-block node.
        self.nodes[ni].set_used(false);
        self.nodes[ni].data_offset = offset;
        self.nodes[ni].set_size(size);
        self.place_in_bin(node_index);
        self.live_allocs -= 1;
    }

    /// [`Self::grow`] in quanta.
    fn grow_quanta(&mut self, additional: u32) -> Result<(), AllocError> {
        if additional == 0 {
            return Ok(());
        }
        let new_size = self
            .size
            .checked_add(additional)
            .filter(|&s| s <= MAX_QUANTA)
            .ok_or(AllocError::TooLarge)?;

        let tail = self.tail;
        let ti = tail.get() as usize;
        if self.nodes[ti].is_used() {
            // Trailing used block: the added range is a new block.
            if self.spare_nodes() == 0 {
                return Err(AllocError::OutOfNodes);
            }
            let new_idx = self.insert_node_into_bin(additional, self.size);
            self.nodes[new_idx.get() as usize].neighbor_prev = Some(tail);
            self.nodes[ti].neighbor_next = Some(new_idx);
            self.tail = new_idx;
        } else {
            // Trailing free block: extend it in place.
            self.unlink_from_bin(tail);
            let grown = self.nodes[ti].data_size() + additional;
            self.nodes[ti].set_size(grown);
            self.place_in_bin(tail);
        }

        self.size = new_size;
        Ok(())
    }

    // -- internals ---------------------------------------------------------

    /// Pop the first free-block node from any bin `>= start_bin`.
    /// Every block found by this path is guaranteed to satisfy the
    /// originating allocation request, since `start_bin` was produced
    /// by `uint_to_float_round_up(size)`.
    #[inline]
    fn pop_best_fit_from_bin(&mut self, start_bin: u32) -> Option<NonZeroU32> {
        let bin = self.first_nonempty_bin_from(start_bin)?;
        self.pop_head_from_bin(bin as usize)
    }

    /// Lowest non-empty bin `>= start_bin`: two bit searches over the
    /// two-level bitmap.
    #[inline]
    fn first_nonempty_bin_from(&self, start_bin: u32) -> Option<u32> {
        if start_bin as usize >= NUM_LEAF_BINS {
            return None;
        }
        let top_bin = start_bin >> TOP_BINS_INDEX_SHIFT;
        let leaf_bin = start_bin & LEAF_BINS_INDEX_MASK;

        let leaf_mask = u32::from(self.used_bins[top_bin as usize]) & (u32::MAX << leaf_bin);
        let (top, leaf) = if leaf_mask != 0 {
            (top_bin, leaf_mask.trailing_zeros())
        } else {
            // Nothing in our top bin at/above `leaf_bin`; jump to the
            // next occupied top bin, then pick its lowest leaf.
            let next_top = find_lowest_bit_set_after(self.used_bins_top, top_bin + 1)?;
            (
                next_top,
                u32::from(self.used_bins[next_top as usize]).trailing_zeros(),
            )
        };

        Some((top << TOP_BINS_INDEX_SHIFT) | leaf)
    }

    /// Slow-path fallback for the round-up / round-down asymmetry.
    /// Walks the free-list of a specific bin (not searching above)
    /// and returns the first block whose **actual** data size
    /// satisfies the request. O(k) in the size of one bin's free
    /// list, which is typically small.
    ///
    /// `limit` caps how many nodes are inspected: the slow path passes
    /// `u32::MAX`, [`Self::probe_round_down_bin`] [`ROUND_DOWN_PROBE`].
    fn pop_verified_fit_from_bin(&mut self, bin: u32, size: u32, limit: u32) -> Option<NonZeroU32> {
        let mut maybe = self.bin_indices[bin as usize];
        let mut seen = 0;
        while let Some(node_idx) = maybe
            && seen < limit
        {
            seen += 1;
            let node = self.nodes[node_idx.get() as usize];
            if node.data_size() >= size {
                // Unlink without returning the node to the free stack:
                // `split_and_issue` immediately reuses it as the
                // in-use node for the issued Allocation.
                self.unlink_from_bin(node_idx);
                return Some(node_idx);
            }
            maybe = node.bin_list_next;
        }
        None
    }

    /// Allocate `size` from the head of non-empty `bin` when what is left
    /// of the block stays in `bin`; see [`Self::carve_in_place`]. The
    /// common case when allocations carve up one large block. `None`
    /// leaves everything as it was.
    #[inline]
    fn split_in_place(&mut self, bin: u32, size: u32) -> Option<Issued> {
        let head = self.bin_indices[bin as usize]?;
        let block = self.nodes[head.get() as usize];
        let rest = block.data_size() - size;
        if rest < small_float::float_to_uint(bin) {
            return None;
        }
        // carve_in_place without the part before `at`, which this case
        // never has: measurably cheaper on the unaligned path.
        let hi = head.get() as usize;
        self.nodes[hi].data_offset += size;
        self.nodes[hi].set_size(rest);
        self.free_storage -= size;
        let node = self.take_node(Node {
            data_offset: block.data_offset,
            size_and_used: size | USED_FLAG,
            neighbor_prev: block.neighbor_prev,
            neighbor_next: Some(head),
            ..Node::default()
        });
        self.nodes[hi].neighbor_prev = Some(node);
        if let Some(p) = block.neighbor_prev {
            self.nodes[p.get() as usize].neighbor_next = Some(node);
        }
        self.live_allocs += 1;
        Some(Issued {
            offset: block.data_offset,
            node,
        })
    }

    /// Cut `[at, at + size)` out of the free block `node_idx` when the
    /// part after it is non-empty and stays in the block's bin. The free
    /// node keeps that part where it is in its list, its offset moved
    /// up; the allocation gets a new node, and so does the part before
    /// `at`, if any. No list or bitmap is touched for the block itself,
    /// which is most of the cost of taking a block out of its bin and
    /// putting the rest back (perf: the loads and stores of the bin
    /// heads). Needs two spare nodes, which fewer than `max_allocs` live
    /// allocations guarantee.
    #[inline]
    fn carve_in_place(&mut self, node_idx: NonZeroU32, at: u32, size: u32) -> Issued {
        let ni = node_idx.get() as usize;
        let block = self.nodes[ni];
        let lo = block.data_offset;
        let end = at + size;
        debug_assert!(!block.is_used() && lo <= at && end < lo + block.data_size());
        self.nodes[ni].data_offset = end;
        self.nodes[ni].set_size(lo + block.data_size() - end);
        self.free_storage -= end - lo;
        let alloc = self.take_node(Node {
            data_offset: at,
            size_and_used: size | USED_FLAG,
            neighbor_next: Some(node_idx),
            ..Node::default()
        });
        self.nodes[ni].neighbor_prev = Some(alloc);
        // What now follows the block's old left neighbour: the part before
        // `at` as a free block of its own, or the allocation.
        let first = if at > lo {
            let front = self.insert_node_into_bin(at - lo, lo);
            self.nodes[front.get() as usize].neighbor_prev = block.neighbor_prev;
            self.nodes[front.get() as usize].neighbor_next = Some(alloc);
            self.nodes[alloc.get() as usize].neighbor_prev = Some(front);
            front
        } else {
            self.nodes[alloc.get() as usize].neighbor_prev = block.neighbor_prev;
            alloc
        };
        if let Some(p) = block.neighbor_prev {
            self.nodes[p.get() as usize].neighbor_next = Some(first);
        }
        self.live_allocs += 1;
        Issued {
            offset: at,
            node: alloc,
        }
    }

    /// Pop the head node from a specific bin, updating bin-mask bits
    /// if the bin becomes empty. Internal helper: caller is
    /// responsible for having already verified the bin is non-empty
    /// and contains blocks that fit.
    #[inline]
    fn pop_head_from_bin(&mut self, bin: usize) -> Option<NonZeroU32> {
        let node_idx = self.bin_indices[bin]?;
        let ni = node_idx.get() as usize;
        let next = self.nodes[ni].bin_list_next;

        self.bin_indices[bin] = next;
        self.free_storage -= self.nodes[ni].data_size();
        match next {
            Some(n) => self.nodes[n.get() as usize].bin_list_prev = None,
            #[allow(clippy::cast_possible_truncation)]
            None => self.clear_bin_bit(bin as u32),
        }

        Some(node_idx)
    }

    /// Take a block node (already removed from its bin by one of the
    /// `pop_*` helpers), carve `size` bytes off its head, push the
    /// remainder back (if any), and issue the result.
    ///
    /// The passed-in `node_idx` is reused as the in-use node for the
    /// returned [`Allocation`]: it never goes through the free-node
    /// stack, and doesn't until [`Self::free`] absorbs it.
    #[inline]
    fn split_and_issue(&mut self, node_idx: NonZeroU32, size: u32) -> Issued {
        let ni = node_idx.get() as usize;
        let total_size = self.nodes[ni].data_size();
        self.nodes[ni].set_size(size);
        self.nodes[ni].set_used(true);
        self.live_allocs += 1;

        let remainder = total_size - size;
        let data_offset = self.nodes[ni].data_offset;

        if remainder > 0 {
            let new_idx = self.insert_node_into_bin(remainder, data_offset + size);
            let neighbor_next = self.nodes[ni].neighbor_next;

            // Splice the new node between us and our old next neighbour.
            match neighbor_next {
                Some(nn) => self.nodes[nn.get() as usize].neighbor_prev = Some(new_idx),
                None => self.tail = new_idx,
            }
            self.nodes[new_idx.get() as usize].neighbor_prev = Some(node_idx);
            self.nodes[new_idx.get() as usize].neighbor_next = neighbor_next;
            self.nodes[ni].neighbor_next = Some(new_idx);
        }

        Issued {
            offset: data_offset,
            node: node_idx,
        }
    }

    /// Take a node, make it a free block of `size` at `data_offset`
    /// with no neighbours yet, and put it in its bin. The caller has
    /// checked [`Self::spare_nodes`] and links the neighbours.
    #[inline]
    fn insert_node_into_bin(&mut self, size: u32, data_offset: u32) -> NonZeroU32 {
        let node_idx = self.take_node(Node {
            data_offset,
            size_and_used: size, // USED_FLAG clear = free
            ..Node::default()
        });
        self.place_in_bin(node_idx);
        node_idx
    }

    /// Put an existing free node (offset and size set) at the head of
    /// its bin. Does not touch the free-node stack: [`Self::free`]
    /// re-purposes the in-use node as the merged free block this way.
    #[inline]
    fn place_in_bin(&mut self, node_idx: NonZeroU32) {
        let ni = node_idx.get() as usize;
        let size = self.nodes[ni].data_size();
        let bin = small_float::uint_to_float_round_down(size);
        let head = self.bin_indices[bin as usize];

        if let Some(h) = head {
            self.nodes[h.get() as usize].bin_list_prev = Some(node_idx);
        } else {
            let top = bin >> TOP_BINS_INDEX_SHIFT;
            self.used_bins[top as usize] |= 1 << (bin & LEAF_BINS_INDEX_MASK);
            self.used_bins_top |= 1 << top;
        }
        self.nodes[ni].bin_list_next = head;
        self.nodes[ni].bin_list_prev = None;
        self.bin_indices[bin as usize] = Some(node_idx);
        self.free_storage += size;
    }

    /// Take a free node out of its bin in O(1). Does **not** push it on
    /// the free-node stack: the caller either reuses it (allocation)
    /// or returns it ([`Self::remove_node_from_bin`]).
    #[inline]
    fn unlink_from_bin(&mut self, node_idx: NonZeroU32) {
        let node = self.nodes[node_idx.get() as usize];
        let bin = small_float::uint_to_float_round_down(node.data_size());

        if let Some(p) = node.bin_list_prev {
            self.nodes[p.get() as usize].bin_list_next = node.bin_list_next;
        } else {
            debug_assert_eq!(self.bin_indices[bin as usize], Some(node_idx));
            self.bin_indices[bin as usize] = node.bin_list_next;
            if node.bin_list_next.is_none() {
                self.clear_bin_bit(bin);
            }
        }
        if let Some(n) = node.bin_list_next {
            self.nodes[n.get() as usize].bin_list_prev = node.bin_list_prev;
        }

        self.free_storage -= node.data_size();
    }

    /// Unlink a node from its bin *and* return it to the free-node
    /// stack: a neighbour absorbed into the block being freed.
    #[inline]
    fn remove_node_from_bin(&mut self, node_idx: NonZeroU32) {
        self.unlink_from_bin(node_idx);
        self.return_node(node_idx);
    }

    /// Bin `bin` just became empty: clear its leaf bit, and the top
    /// bit when that empties the leaf. Without a branch on the second
    /// part, which is the one the predictor gets wrong under churn.
    #[inline]
    fn clear_bin_bit(&mut self, bin: u32) {
        let top = bin >> TOP_BINS_INDEX_SHIFT;
        let leaf = &mut self.used_bins[top as usize];
        *leaf &= !(1 << (bin & LEAF_BINS_INDEX_MASK));
        self.used_bins_top &= !(u32::from(*leaf == 0) << top);
    }
}

// =============================================================================
// Public API
// =============================================================================

impl Allocator {
    /// Allocate `size` bytes, rounded up to the quantum.
    ///
    /// # Errors
    ///
    /// [`AllocError::OutOfSpace`] if no free block is large enough,
    /// [`AllocError::OutOfNodes`] if every node is in use,
    /// [`AllocError::ZeroSize`] and [`AllocError::TooLarge`] for sizes
    /// it cannot hand out at all.
    #[inline]
    pub fn allocate(&mut self, size: u64) -> Result<Allocation, AllocError> {
        let size = self.quanta(size)?;
        self.allocate_quanta(size).map(|i| self.handle(i))
    }

    /// Allocate `size` bytes at an offset that is a multiple of
    /// `alignment`, a power of two.
    ///
    /// The bytes skipped to reach alignment go back to the free lists,
    /// they are not carried inside the allocation, unless the node pool
    /// is too short for the extra free block; [`Self::info`] then
    /// reports them as part of it. An alignment up to the quantum costs
    /// nothing: every offset is a multiple of the quantum.
    ///
    /// # Errors
    ///
    /// As [`Self::allocate`], and [`AllocError::InvalidAlignment`].
    #[inline]
    pub fn allocate_aligned(
        &mut self,
        size: u64,
        alignment: u64,
    ) -> Result<Allocation, AllocError> {
        if !alignment.is_power_of_two() {
            return Err(AllocError::InvalidAlignment);
        }
        let size = self.quanta(size)?;
        let alignment = alignment >> self.quantum_shift;
        let issued = if alignment <= 1 {
            self.allocate_quanta(size)
        } else {
            // An alignment past the capacity leaves offset 0 only, which
            // any power of two above the capacity says as well.
            let alignment = u32::try_from(alignment).map_or(1 << 31, |a| a.min(1 << 31));
            self.allocate_aligned_quanta(size, alignment)
        };
        issued.map(|i| self.handle(i))
    }

    /// Free an allocation, merging it with free neighbours.
    ///
    /// Freeing the same handle twice does not compile: `free` takes it by
    /// value.
    ///
    /// # Panics
    ///
    /// If the allocation is from another allocator, or from before a
    /// [`Self::reset`].
    #[allow(clippy::needless_pass_by_value)] // consuming the handle is the point
    pub fn free(&mut self, allocation: Allocation) {
        self.check_owner(&allocation);
        self.free_node(allocation.node);
    }

    /// Free an allocation once `value` is reached: the timeline
    /// semaphore value, fence or frame number after which the GPU no
    /// longer uses it. [`Self::retire`] frees it.
    ///
    /// The usual frame loop, with three frames in flight:
    ///
    /// ```
    /// let mut heap = holeinone::Allocator::new(64 << 20);
    /// for frame in 0..10_u64 {
    ///     // Frees what frame - 3 allocated: its GPU work is done.
    ///     heap.retire(frame.saturating_sub(3));
    ///     let uniforms = heap.allocate_aligned(64 << 10, 256)?;
    ///     // ... record and submit ...
    ///     heap.free_after(uniforms, frame);
    /// }
    /// assert!(heap.stats().pending <= 4);
    /// # Ok::<(), holeinone::AllocError>(())
    /// ```
    ///
    /// Values are expected not to go down. One that does is raised to
    /// the largest seen so far, so it is freed later, never earlier.
    ///
    /// # Panics
    ///
    /// As [`Self::free`].
    #[allow(clippy::needless_pass_by_value)] // consuming the handle is the point
    pub fn free_after(&mut self, allocation: Allocation, value: u64) {
        self.check_owner(&allocation);
        self.pending_max = self.pending_max.max(value);
        self.pending.push_back((self.pending_max, allocation.node));
    }

    /// Free every allocation passed to [`Self::free_after`] with a value
    /// up to `completed`, and return how many.
    pub fn retire(&mut self, completed: u64) -> u32 {
        let mut freed = 0;
        while let Some(&(value, node)) = self.pending.front()
            && value <= completed
        {
            self.pending.pop_front();
            self.free_node(node);
            freed += 1;
        }
        freed
    }

    /// Offset and size of a live allocation.
    ///
    /// # Panics
    ///
    /// As [`Self::free`].
    #[must_use]
    pub fn info(&self, allocation: &Allocation) -> AllocationInfo {
        self.check_owner(allocation);
        self.info_of(allocation.node)
    }

    /// Every live allocation, in no particular order. O(nodes ever
    /// used): for debugging, leak reports and defragmentation, not for
    /// the hot path.
    pub fn allocations(&self) -> impl Iterator<Item = AllocationInfo> + '_ {
        (1..self.nodes.len()).filter_map(|i| {
            #[allow(clippy::cast_possible_truncation)] // nodes.len() <= max_nodes + 1
            let node = NonZeroU32::new(i as u32)?;
            self.nodes[i].is_used().then(|| self.info_of(node))
        })
    }

    /// Free space and live allocations.
    #[must_use]
    pub fn stats(&self) -> Stats {
        let largest_free = self.used_bins_top.checked_ilog2().map_or(0, |top| {
            // A set top bit means a non-empty leaf below it.
            let leaf = u32::from(self.used_bins[top as usize])
                .checked_ilog2()
                .unwrap_or(0);
            small_float::float_to_uint((top << TOP_BINS_INDEX_SHIFT) | leaf)
        });
        Stats {
            free: self.bytes(self.free_storage),
            largest_free: self.bytes(largest_free),
            allocations: self.live_allocs,
            #[allow(clippy::cast_possible_truncation)] // pending <= live_allocs
            pending: self.pending.len() as u32,
        }
    }

    /// Extend the range by `additional` bytes (rounded down to the
    /// quantum) at its end. Live allocations keep their offsets.
    ///
    /// ```
    /// let mut heap = holeinone::Allocator::new(256);
    /// let a = heap.allocate(256)?;
    /// heap.grow(256)?;
    /// let b = heap.allocate(256)?;
    /// assert_eq!(b.offset(), 256);
    /// # heap.free(a); heap.free(b);
    /// # Ok::<(), holeinone::AllocError>(())
    /// ```
    ///
    /// Closes pcwalton's [issue #8]; inspired by [tonadr1022's C++
    /// fork][tonadr].
    ///
    /// [issue #8]: https://github.com/pcwalton/offset-allocator/issues/8
    /// [tonadr]: https://github.com/tonadr1022/OffsetAllocator
    ///
    /// # Errors
    ///
    /// [`AllocError::TooLarge`] if the new capacity is beyond
    /// `quantum × (2³¹ − 1)` bytes, [`AllocError::OutOfNodes`] if the last
    /// block is in use and no node is left for the added range.
    pub fn grow(&mut self, additional: u64) -> Result<(), AllocError> {
        let additional =
            u32::try_from(additional >> self.quantum_shift).map_err(|_| AllocError::TooLarge)?;
        self.grow_quanta(additional)
    }

    /// Whether no allocations are live (including pending
    /// [`Self::free_after`] handles).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_allocs == 0
    }

    /// Capacity in bytes: a multiple of the quantum.
    #[must_use]
    pub const fn capacity(&self) -> u64 {
        (self.size as u64) << self.quantum_shift
    }

    /// The unit of every offset and size, in bytes.
    #[must_use]
    pub const fn quantum(&self) -> u64 {
        1 << self.quantum_shift
    }

    /// The most live allocations, see [`Builder::max_allocations`].
    #[must_use]
    pub const fn max_allocations(&self) -> u32 {
        self.max_allocs
    }

    /// `size` bytes in quanta, rounded up.
    #[inline]
    const fn quanta(&self, size: u64) -> Result<u32, AllocError> {
        if size == 0 {
            return cold_err(AllocError::ZeroSize);
        }
        let quanta = ((size - 1) >> self.quantum_shift) + 1;
        if quanta > MAX_QUANTA as u64 {
            return cold_err(AllocError::TooLarge);
        }
        #[allow(clippy::cast_possible_truncation)] // checked above
        Ok(quanta as u32)
    }

    #[inline]
    const fn bytes(&self, quanta: u32) -> u64 {
        (quanta as u64) << self.quantum_shift
    }

    #[inline]
    const fn handle(&self, issued: Issued) -> Allocation {
        Allocation {
            offset: self.bytes(issued.offset),
            node: issued.node,
            owner: self.owner,
        }
    }

    fn info_of(&self, node: NonZeroU32) -> AllocationInfo {
        let n = &self.nodes[node.get() as usize];
        AllocationInfo {
            id: AllocationId(node),
            offset: self.bytes(n.data_offset),
            size: self.bytes(n.data_size()),
        }
    }

    #[inline]
    fn check_owner(&self, allocation: &Allocation) {
        assert_eq!(
            allocation.owner, self.owner,
            "allocation from another allocator, or from before a reset"
        );
    }
}

impl fmt::Debug for Allocator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("Allocator")
            .field("capacity", &self.capacity())
            .field("quantum", &self.quantum())
            .field("free", &stats.free)
            .field("allocations", &stats.allocations)
            .field("max_allocations", &self.max_allocs)
            .finish_non_exhaustive()
    }
}

/// An allocation as the internals see it, in quanta.
#[derive(Clone, Copy)]
struct Issued {
    offset: u32,
    node: NonZeroU32,
}

// =============================================================================
// Helpers
// =============================================================================

/// Lowest set bit of `mask` at position `>= start_bit`, `start_bit <= 32`.
#[inline]
const fn find_lowest_bit_set_after(mask: u32, start_bit: u32) -> Option<u32> {
    let masked = mask & u32::MAX.unbounded_shl(start_bit);
    if masked == 0 {
        None
    } else {
        Some(masked.trailing_zeros())
    }
}

#[inline]
const fn align_up(value: u32, alignment: u32) -> u32 {
    (value + alignment - 1) & !(alignment - 1)
}

/// Cold-path wrapper for error returns from [`Allocator::allocate`].
/// The hint nudges LLVM to lay the error branch out-of-line so the
/// happy-path instruction fetch stays straight-through.
#[cold]
#[inline(never)]
const fn cold_err<T>(e: AllocError) -> Result<T, AllocError> {
    Err(e)
}

#[cfg(test)]
impl Allocator {
    /// Every structural invariant, by brute force. Panics on the first
    /// one broken. For tests only: O(nodes + bins).
    #[allow(clippy::too_many_lines)] // one check after another, nothing to factor
    fn check_invariants(&self) {
        let node = |i: NonZeroU32| &self.nodes[i.get() as usize];

        // Address chain: from the tail back to offset 0, contiguous,
        // no two free blocks adjacent, links symmetric.
        let tail = node(self.tail);
        assert!(tail.neighbor_next.is_none(), "tail has a next neighbour");
        assert_eq!(
            tail.data_offset + tail.data_size(),
            self.size,
            "tail does not end at size"
        );
        let (mut chain, mut free, mut live) = (0u32, 0u32, 0u32);
        let mut cur = Some(self.tail);
        let mut end = self.size;
        let mut next_free = false;
        while let Some(i) = cur {
            let n = node(i);
            assert!(n.data_size() > 0, "empty block in chain");
            assert_eq!(
                n.data_offset + n.data_size(),
                end,
                "gap or overlap at {end}"
            );
            assert!(
                !next_free || n.is_used(),
                "two free blocks adjacent at {end}"
            );
            if let Some(p) = n.neighbor_prev {
                assert_eq!(node(p).neighbor_next, Some(i), "asymmetric neighbour link");
            }
            if n.is_used() {
                live += 1;
            } else {
                free += n.data_size();
            }
            next_free = !n.is_used();
            end = n.data_offset;
            chain += 1;
            cur = n.neighbor_prev;
        }
        assert_eq!(end, 0, "chain does not start at 0");
        assert_eq!(chain, self.nodes_in_use, "nodes_in_use");
        assert_eq!(live, self.live_allocs, "live_allocs");
        assert_eq!(free, self.free_storage, "free_storage");

        // Bins: lists doubly linked, every member free and in the
        // right bin, bitmap bits exactly the non-empty bins.
        let mut in_bins = 0u32;
        for (bin, head) in self.bin_indices.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            let (top, leaf) = (
                bin >> TOP_BINS_INDEX_SHIFT,
                bin as u32 & LEAF_BINS_INDEX_MASK,
            );
            let bit = self.used_bins[top] >> leaf & 1 == 1;
            assert_eq!(bit, head.is_some(), "leaf bit of bin {bin}");
            let mut prev = None;
            let mut cur = *head;
            while let Some(i) = cur {
                let n = node(i);
                assert!(!n.is_used(), "used block in bin {bin}");
                assert_eq!(
                    small_float::uint_to_float_round_down(n.data_size()) as usize,
                    bin
                );
                assert_eq!(n.bin_list_prev, prev, "bin {bin} back link");
                prev = cur;
                cur = n.bin_list_next;
                in_bins += 1;
            }
        }
        for top in 0..NUM_TOP_BINS {
            assert_eq!(
                self.used_bins_top >> top & 1 == 1,
                self.used_bins[top] != 0,
                "top bit {top}"
            );
        }
        assert_eq!(in_bins, chain - live, "free blocks outside the bins");

        // Free-node stack: the nodes in no block, each exactly once.
        let mut stacked = 0usize;
        let mut cur = self.free_node_head;
        while let Some(i) = cur {
            let n = node(i);
            assert!(
                !n.is_used() && n.data_size() == 0,
                "live node on the free stack"
            );
            stacked += 1;
            assert!(stacked < self.nodes.len(), "cycle in the free stack");
            cur = n.bin_list_next;
        }
        assert_eq!(
            stacked + self.nodes_in_use as usize,
            self.nodes.len() - 1,
            "lost nodes"
        );
        assert!(self.nodes.len() - 1 <= self.max_nodes as usize);
        assert!(chain - live <= live + 1, "more free blocks than live + 1");
        assert!(
            self.pending.iter().all(|&(_, n)| node(n).is_used()),
            "pending node not in use"
        );
        assert!(
            self.pending
                .iter()
                .zip(self.pending.iter().skip(1))
                .all(|(a, b)| a.0 <= b.0)
        );
    }
}

#[cfg(test)]
mod tests;
