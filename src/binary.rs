use bytemuck::{Pod, Zeroable};
use itertools::Itertools;
use ndarray::Array1;
use rand::prelude::*;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::{
    array,
    hash::{Hash, Hasher},
    ops::{BitXor, Deref, DerefMut},
};

use crate::{Bundle, Hypervector, IntegerHV};

#[repr(transparent)]
#[derive(Clone, PartialEq, Eq, Copy, Debug)]
pub struct BinaryHV<const N: usize = 512>(pub [u32; N]);

impl<const N: usize> Default for BinaryHV<N> {
    fn default() -> Self {
        Self([0; N])
    }
}

impl<const N: usize> From<[u32; N]> for BinaryHV<N> {
    fn from(words: [u32; N]) -> Self {
        Self(words)
    }
}

unsafe impl<const N: usize> Zeroable for BinaryHV<N> {}
unsafe impl<const N: usize> Pod for BinaryHV<N> {}

impl<const N: usize> Deref for BinaryHV<N> {
    type Target = [u32; N];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<const N: usize> DerefMut for BinaryHV<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<const N: usize> Hash for BinaryHV<N> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<const N: usize> BitXor for BinaryHV<N> {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> BinaryHV<N> {
        // Element-wise XOR over 256 lanes. This is a few hundred nanoseconds of
        // work that the compiler auto-vectorizes (SIMD); dispatching it to a
        // thread pool would cost orders of magnitude more in overhead.
        Self(array::from_fn(|i| self[i] ^ rhs[i]))
    }
}

impl<const N: usize> BinaryHV<N> {
    pub const BITS: usize = N * 32;
    pub const BYTES: usize = N * 4;

    pub fn new() -> Self {
        let mut rng = rand::rng();
        let arr: [u32; N] = rng.random();
        Self(arr)
    }

    /// Build `n` hypervectors representing an ordered numeric range.
    ///
    /// `out[0]` is a fresh random hypervector and `out[n - 1]` is its exact
    /// complement; the `n - 1` steps between them each flip `~BITS / (n - 1)`
    /// *previously-unflipped* bits. Because the bits are drawn from a single
    /// shuffled permutation (a disjoint partition), no bit is ever flipped
    /// twice — so similarity decreases monotonically with numeric distance
    /// and the endpoints are exact opposites. For a 0..=10 scale (11 values),
    /// call `range(11)`.
    pub fn range(n: usize) -> Vec<BinaryHV<N>> {
        assert!(n > 0, "range needs at least one hypervector");
        assert!(
            n <= Self::BITS + 1,
            "range needs at most BITS + 1 hypervectors ({}), got {}: beyond that the \
             steps have no bits left to flip and levels repeat",
            Self::BITS + 1,
            n
        );
        let base = Self::new();

        // The order in which every bit is flipped, each exactly once. This
        // shuffled permutation IS the "which bits have been flipped" tracking:
        // partitioning it into disjoint chunks guarantees a bit is never
        // re-flipped (which would walk the similarity backward).
        let mut order: Vec<usize> = (0..Self::BITS).collect();
        order.shuffle(&mut rand::rng());

        let mut out = Vec::with_capacity(n);
        out.push(base);

        let steps = n - 1; // edges between the n levels
        let mut current = base;
        let mut cursor = 0;
        for step in 0..steps {
            // Distribute the `BITS % steps` remainder over the first few
            // steps so the final level is the exact complement of the first.
            let take = Self::BITS / steps + if step < Self::BITS % steps { 1 } else { 0 };
            current.flip_bits(&order[cursor..cursor + take]);
            cursor += take;
            out.push(current);
        }
        out
    }

    pub fn multi(n: usize) -> Vec<BinaryHV<N>> {
        assert!(n > 0, "multi needs at least one hypervector");
        (0..n).into_par_iter().map(|_| BinaryHV::new()).collect()
    }

    /// Flip each of the given bit positions in place (packed single-bit XOR).
    fn flip_bits(&mut self, bits: &[usize]) {
        for &bit in bits {
            self.0[bit / 32] ^= 1u32 << (bit % 32);
        }
    }

    /// Return a copy of `self` with `percent` of its bits flipped, where
    /// `percent` is a fraction in `0.0..=1.0`. At `0.0` the result is identical;
    /// at `0.5` it is orthogonal (similarity ~0.5); at `1.0` it is the exact
    /// complement. Bits are drawn from a shuffled permutation, so each chosen
    /// bit flips exactly once.
    pub fn noise(&self, percent: f32) -> Self {
        assert!(
            (0.0..=1.0).contains(&percent),
            "percent must be in 0.0..=1.0"
        );
        let mut current = *self;
        let take = (Self::BITS as f32 * percent).round() as usize;
        let mut order: Vec<usize> = (0..Self::BITS).collect();
        order.shuffle(&mut rand::rng());
        current.flip_bits(&order[0..take]);
        current
    }

    /// Cyclically rotate all [`BITS`](Self::BITS) bits right by `bits`
    /// positions, carrying across the 32-bit word boundaries. This is the
    /// engine behind [`permute`](Hypervector::permute).
    fn rotated_right(&self, bits: usize) -> Self {
        let bits = bits % Self::BITS;
        if bits == 0 {
            return *self;
        }
        let mut words = self.0;
        words.rotate_right(bits / 32); // whole-word rotation
        let bit_shift = (bits % 32) as u32;
        if bit_shift == 0 {
            return Self(words);
        }
        // Sub-word shift: each word takes its own high bits plus the low bits
        // spilling out of the previous word.
        Self(array::from_fn(|i| {
            (words[i] >> bit_shift) | (words[(i + N - 1) % N] << (32 - bit_shift))
        }))
    }

    /// In-place [`permute`](Hypervector::permute), for hot loops that want to
    /// avoid the clone.
    pub fn permute_mut(&mut self, shift: i32) {
        *self = self.rotated_right(shift.rem_euclid(Self::BITS as i32) as usize);
    }

    /// Hamming distance: the number of *disagreeing* bits, i.e. `count_ones`
    /// of the XOR. Exposed raw so callers can compare without paying for the
    /// floating-point division in [`similarity`](Hypervector::similarity).
    /// Serial popcount over the words auto-vectorizes; a thread pool would only
    /// add overhead.
    pub fn hamming(&self, other: &Self) -> u32 {
        self.iter()
            .zip(other.iter())
            .map(|(x, y)| (x ^ y).count_ones())
            .sum()
    }
}

impl<const N: usize> Hypervector for BinaryHV<N> {
    const DIMS: usize = N * 32;

    fn random() -> Self {
        Self::new()
    }

    fn identity() -> Self {
        Self::default()
    }

    fn bind(&self, other: &Self) -> Self {
        *self ^ *other
    }

    fn unbind(&self, other: &Self) -> Self {
        // XOR is its own inverse, so unbinding is the same operation.
        *self ^ *other
    }

    fn permute(&self, shift: i32) -> Self {
        self.rotated_right(shift.rem_euclid(Self::BITS as i32) as usize)
    }

    /// Normalized fraction of agreeing bits: 1.0 identical, 0.5 orthogonal,
    /// 0.0 opposite. This is `hamming` scaled into `[0.0, 1.0]`; call
    /// [`hamming`](Self::hamming) directly to skip the division.
    fn similarity(&self, other: &Self) -> f64 {
        (Self::BITS - self.hamming(other) as usize) as f64 / Self::BITS as f64
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(N * 4);
        for word in self.0.iter() {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut chunks = bytes.chunks_exact(4);
        let words = array::from_fn(|_| {
            u32::from_le_bytes(chunks.next().unwrap().try_into().unwrap())
        });
        assert!(chunks.remainder().is_empty());
        Self(words)
    }
}

impl<const N: usize> Bundle for BinaryHV<N> {
    type Acc = IntegerHV<N>;

    /// Bundle via [`majority`](BinaryHV::majority), the bit-sliced vote, which
    /// tallies directly in packed form and never materializes the `IntegerHV`
    /// accumulator.
    fn bundle(items: &[Self]) -> Self {
        Self::majority(items)
    }
}

impl<const N: usize> BinaryHV<N> {
    /// Majority vote (bundling) over a slice of hypervectors: each output bit
    /// is the value held by most inputs, ties broken toward 1. An empty slice
    /// yields [`identity`](Hypervector::identity).
    ///
    /// This is bit-sliced: instead of summing into an integer counter per bit,
    /// it keeps a "vertical" binary counter across the 32 bit positions of a
    /// word and adds each vector in with half-adder logic. So it produces the
    /// same result as thresholding an [`IntegerHV`] accumulator, but without
    /// ever materializing one.
    pub fn majority(vectors: &[Self]) -> Self {
        let n = vectors.len();
        if n == 0 {
            return Self::identity();
        }

        // Even counts can tie at exactly n/2; odd counts never tie.
        let even = n.is_multiple_of(2);

        // Bits needed to hold a count of `n`, e.g. n=1000 needs 10 (2^10=1024).
        let depth = (usize::BITS - n.leading_zeros()) as usize;

        // The threshold for a strict majority (> n/2).
        let threshold = n / 2;

        let mut result = [0u32; N];

        let mut accumulators = [0u32; 32];
        assert!(
            depth <= accumulators.len(),
            "majority of {n} vectors overflows the {}-bit vertical counter",
            accumulators.len()
        );
        // Process one u32 word (32 bit positions) at a time.
        for (i, result_word) in result.iter_mut().enumerate() {
            // Vertical counter for this word: accumulators[0] holds the 1s bit
            // of each position's count, accumulators[1] the 2s bit, etc. Reused
            // across words to avoid reallocating.
            accumulators[..depth].fill(0);

            // --- PHASE A: Vertical Addition ---
            for vector in vectors {
                let mut carry = vector.0[i];

                // Add 'carry' to the number stored in 'accumulators'
                for a_slot in accumulators.iter_mut().take(depth) {
                    let a = *a_slot;
                    // Half-adder logic: Sum = A ^ B; Carry = A & B
                    *a_slot = a ^ carry;
                    carry &= a;

                    // Optimization: If carry is zero, the addition chain stops early
                    if carry == 0 {
                        break;
                    }
                }
            }

            // --- PHASE B: Vertical Comparison (Sum > Threshold) ---
            let mut majority_mask = 0u32; // Bits that are DEFINITELY > threshold
            let mut undecided_mask = !0u32; // Bits where we aren't sure yet

            // Scan from Most Significant Bit (MSB) down to 0
            for bit in (0..depth).rev() {
                let accum_bits = accumulators[bit];

                // Is the bit set in the scalar 'threshold' constant?
                let threshold_bit_set = (threshold >> bit) & 1 == 1;

                if !threshold_bit_set {
                    // Case 1: Threshold has a 0 here.
                    // If Accumulator has a 1 here, Accumulator is BIGGER. We win.
                    let winners = accum_bits & undecided_mask;
                    majority_mask |= winners;

                    // Those lanes are decided; remove them from undecided
                    undecided_mask &= !winners;
                } else {
                    // Case 2: Threshold has a 1 here.
                    // If Accumulator has a 0 here, Accumulator is SMALLER. We lose.
                    // (We don't update majority_mask, just remove from undecided)
                    let losers = (!accum_bits) & undecided_mask;
                    undecided_mask &= !losers;
                }

                // If all 32 bit positions are decided, stop comparing
                if undecided_mask == 0 {
                    break;
                }
            }

            // --- PHASE C: Break even-count ties toward 1 ---
            // When n is even, positions with count == n/2 stay undecided
            // (sum == threshold, neither > nor <). Resolve them to 1.
            if even {
                majority_mask |= undecided_mask;
            }

            *result_word = majority_mask;
        }

        Self(result)
    }
}

impl From<BinaryHV<512>> for Array1<f32> {
    fn from(value: BinaryHV<512>) -> Self {
        let mut out = Array1::zeros(512 * 32);
        for (w, chunk) in value.iter().zip(&out.iter_mut().chunks(32)) {
            let mut chunk = chunk.collect_vec();
            for i in 0..32 {
                **chunk.get_mut(i).unwrap() = (2 * ((w >> i) & 1) as i32 - 1) as f32;
            }
        }
        out
    }
}
