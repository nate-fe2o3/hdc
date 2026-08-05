use std::{
    array,
    ops::{Add, AddAssign, Deref, DerefMut, Mul, MulAssign, Sub, SubAssign},
};

use crate::{Accumulator, BinaryHV};

/// The per-bit f32 count superposition behind [`BinaryHV`]: the unthresholded
/// bundle, one `f32` per bit.
///
/// Where [`IntegerHV`](crate::IntegerHV) counts integer votes, this keeps
/// real-valued counts — each `add` folds `±1.0` per bit, but
/// [`add_weighted`](Self::add_weighted) can cast a fractional vote and
/// [`*=`](MulAssign) can decay the whole superposition uniformly, so the
/// counts carry continuous confidence instead of tally marks.
///
/// Like [`IntegerHV`](crate::IntegerHV), the counts live on the heap (`Box`)
/// rather than inline: at `N = 512` the backing array is 32 KB — 16× a packed
/// `BinaryHV` — so keeping it inline made every by-value op a 32 KB stack
/// frame, which overflows the ~2 MB stacks of worker threads. Boxed, a moved
/// or cloned accumulator is an 8-byte pointer on the stack. The const generic
/// `N` still ties the dimension to [`BinaryHV<N>`] at the type level.
#[repr(transparent)]
#[derive(Clone, PartialEq, Debug)]
pub struct FloatAcc<const N: usize>(pub Box<[[f32; 32]; N]>);

impl<const N: usize> FloatAcc<N> {
    pub fn zeros() -> FloatAcc<N> {
        Self(Box::new([[0.0f32; 32]; N]))
    }

    /// A random unit accumulator: a random [`BinaryHV`] lifted to ±1.0
    /// counts, the float analog of a random [`IntegerHV`](crate::IntegerHV).
    pub fn new() -> FloatAcc<N> {
        Self::from(BinaryHV::new())
    }

    pub fn multi(num: usize) -> Vec<FloatAcc<N>> {
        (0..num).map(|_| FloatAcc::new()).collect()
    }

    /// Elementwise combine with `rhs` under `op`. The fixed-size
    /// `array::from_fn` keeps every bound static, so the compiler can unroll
    /// and auto-vectorize the inner loop (no heap, no `try_into` round-trip).
    fn zip_map(&self, rhs: &Self, op: impl Fn(f32, f32) -> f32) -> Self {
        Self(Box::new(array::from_fn(|x| {
            array::from_fn(|y| op(self.0[x][y], rhs.0[x][y]))
        })))
    }

    /// Bind by a normalized vector: negate each count wherever `rhs` has a 1
    /// bit, matching [`BinaryHV`]'s XOR `bind` convention (XOR with 1 flips the
    /// bit, which negates its ±1 phasor; XOR with 0 — the identity — keeps
    /// it). Magnitudes are preserved and binding distributes *exactly* over
    /// the superposition — `(A + B).bind(&c)` equals `A.bind(&c) + B.bind(&c)`
    /// — with the unit-magnitude operand enforced by the type.
    pub fn bind(&self, rhs: &BinaryHV<N>) -> Self {
        let mut out = self.clone();
        for (w, chunk) in rhs.iter().zip(out.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v *= 1.0 - 2.0 * ((w >> i) & 1) as f32;
            }
        }
        out
    }

    /// Undo a [`bind`](Self::bind). The ±1 phasors are self-inverse (this is
    /// XOR in count space), so unbinding is the same operation.
    pub fn unbind(&self, rhs: &BinaryHV<N>) -> Self {
        self.bind(rhs)
    }

    /// Bind by another accumulator: elementwise product of the two count
    /// tensors. By distributivity of bind over superposition this is the
    /// bundle of *all* pairwise bindings of the two sides' members — if `self`
    /// holds `Σ aᵢ` and `other` holds `Σ bⱼ`, the result holds `Σᵢⱼ aᵢ ⊗ bⱼ`,
    /// each `aᵢ ⊗ bⱼ` the XOR-bind of two members. Counts multiply, so each
    /// element's weight is the product of the two consensus strengths.
    ///
    /// This generalizes [`bind`](Self::bind), which is the special case where
    /// `other` is a single lifted unit vector — `self.bind_acc(&c.into())`
    /// equals `self.bind(&c)`. Unlike that unit-operand bind, the N×M
    /// cross-terms raise the noise floor, so it is the "binding two bundles"
    /// operation — occasionally useful (distributing a query set over a memory
    /// set), usually avoided. The float analog of
    /// [`IntegerHV::bind_acc`](crate::IntegerHV::bind_acc) and
    /// [`FhrrAcc::bind_acc`](crate::FhrrAcc::bind_acc). There is no
    /// accumulator-operand *unbind*: count space has no division.
    ///
    /// The elementwise product is *negated*: the ±1 lift maps a bit to `2b-1`,
    /// but XOR-bind negates on a 1-bit (`1-2b`), so the raw product of two lift
    /// signs is the sign of their XNOR — the negation of the XOR this crate
    /// binds by.
    pub fn bind_acc(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| -(a * b))
    }

    /// Cosine similarity against a normalized [`BinaryHV`], in `[-1.0, 1.0]`.
    /// The retrieval query — raw count accumulator against a codebook entry —
    /// weighted by the counts, so lopsided votes count for more and cancelled
    /// (zero) positions contribute nothing. NaN if the accumulator is all
    /// zeros.
    pub fn similarity_to(&self, unit: &BinaryHV<N>) -> f32 {
        // Dot against the lifted ±1 phasors (bit 1 -> +1, bit 0 -> -1).
        let dot = self
            .as_flattened()
            .chunks_exact(32)
            .zip(unit.iter())
            .map(|(chunk, w)| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v * (2.0 * ((w >> i) & 1) as f32 - 1.0))
                    .sum::<f32>()
            })
            .sum::<f32>();
        dot / (self.norm() * (BinaryHV::<N>::BITS as f32).sqrt())
    }

    pub fn similarity(&self, rhs: &Self) -> f32 {
        let numerator = self
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum::<f32>())
            .sum::<f32>();
        numerator / (self.norm() * rhs.norm())
    }

    /// Euclidean (L2) norm of the flattened counts.
    fn norm(&self) -> f32 {
        self.iter()
            .map(|x| x.iter().map(|&y| y * y).sum::<f32>())
            .sum::<f32>()
            .sqrt()
    }

    /// Collapse each count to `±1.0`: negative -> -1.0, otherwise -> 1.0.
    /// Ties (a count of 0.0, or a NaN) break toward 1, matching
    /// [`BinaryHV::majority`] and the `FloatAcc -> BinaryHV` threshold.
    pub fn threshold(&mut self) {
        self.iter_mut()
            .for_each(|x| *x = x.map(|a| if a < 0.0 { -1.0 } else { 1.0 }));
    }
}

impl<const N: usize> Default for FloatAcc<N> {
    fn default() -> Self {
        Self::zeros()
    }
}

/// A `FloatAcc` is the unthresholded superposition of `BinaryHV`s: each `add`
/// folds `±1.0` per bit into the running counts, and `finish` thresholds those
/// counts back to a packed binary vector (ties break toward 1, matching
/// [`BinaryHV::majority`]).
impl<const N: usize> Accumulator<BinaryHV<N>> for FloatAcc<N> {
    fn add(&mut self, hv: &BinaryHV<N>) {
        *self += *hv;
    }

    fn finish(self) -> BinaryHV<N> {
        self.into()
    }
}

impl<const N: usize> Deref for FloatAcc<N> {
    type Target = [[f32; 32]; N];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<const N: usize> DerefMut for FloatAcc<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Lift a packed vector into count space: bit 1 -> +1.0, bit 0 -> -1.0.
impl<const N: usize> From<BinaryHV<N>> for FloatAcc<N> {
    fn from(value: BinaryHV<N>) -> Self {
        let mut out = [[0.0f32; 32]; N];
        for (w, chunk) in value
            .iter()
            .zip(out.as_flattened_mut().chunks_exact_mut(32))
        {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = 2.0 * ((w >> i) & 1) as f32 - 1.0;
            }
        }
        Self(Box::new(out))
    }
}

impl<const N: usize> Add for FloatAcc<N> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        self.zip_map(&rhs, |a, b| a + b)
    }
}

impl<const N: usize> Sub for FloatAcc<N> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        self.zip_map(&rhs, |a, b| a - b)
    }
}

impl<const N: usize> AddAssign<BinaryHV<N>> for FloatAcc<N> {
    fn add_assign(&mut self, rhs: BinaryHV<N>) {
        for (w, chunk) in rhs.iter().zip(self.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v += 2.0 * ((w >> i) & 1) as f32 - 1.0;
            }
        }
    }
}

/// Merge another accumulator into this one in place: add the two count tensors
/// elementwise. Unlike the by-value [`Add`], this materializes no result, so a
/// full 32 KB accumulator never crosses a stack frame — the way to combine
/// per-thread partial superpositions in a parallel `reduce`
/// (`|mut a, b| { a += &b; a }`) without overflowing a worker's small stack.
impl<const N: usize> AddAssign<&FloatAcc<N>> for FloatAcc<N> {
    fn add_assign(&mut self, rhs: &FloatAcc<N>) {
        for (a, b) in self.as_flattened_mut().iter_mut().zip(rhs.as_flattened()) {
            *a += *b;
        }
    }
}

/// Un-bundle: exactly remove a previously added vector from the superposition
/// by subtracting its ±1 phasor, restoring the counts as if it were never
/// bundled (up to float rounding). Like the integer and FHRR analogs, this
/// only exists in accumulator space — thresholding to [`BinaryHV`] discards
/// the counts that make exact removal possible.
impl<const N: usize> SubAssign<BinaryHV<N>> for FloatAcc<N> {
    fn sub_assign(&mut self, rhs: BinaryHV<N>) {
        for (w, chunk) in rhs.iter().zip(self.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v -= 2.0 * ((w >> i) & 1) as f32 - 1.0;
            }
        }
    }
}

/// Fold `hv` into the superposition with a scalar `weight`: the vector casts
/// `weight` votes. Superposition is linear, so this composes exactly with
/// everything else — `add_weighted(&v, 2.0)` equals adding `v` twice, `weight`
/// 0.0 is a no-op, and a negative weight repels (weight -1.0 is `-=`).
/// Un-bundling a weighted entry means subtracting with the *same* weight.
///
/// Feeding [`similarity_to`](Self::similarity_to) scores back in as weights
/// gives soft, similarity-gated re-bundling (a cleanup/attention step).
/// Snapshot all the scores *before* the first weighted add — each add shifts
/// the accumulator that later scores would be measured against.
impl<const N: usize> FloatAcc<N> {
    pub fn add_weighted(&mut self, hv: &BinaryHV<N>, weight: f32) {
        for (w, chunk) in hv.iter().zip(self.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v += weight * (2.0 * ((w >> i) & 1) as f32 - 1.0);
            }
        }
    }
}

/// Scale the whole superposition: multiply every count by `rhs`. A positive
/// scale is invisible to queries on the accumulator alone (cosine similarity
/// is scale-invariant) — it matters *relative to later adds*: `acc *= 0.9`
/// before each batch of adds gives exponential decay, so recent vectors
/// outvote old ones. The float replacement for
/// [`IntegerHV::div_ceil`](crate::IntegerHV::div_ceil). Scaling by 0.0 empties
/// the superposition; a negative scale flips every vote.
impl<const N: usize> MulAssign<f32> for FloatAcc<N> {
    fn mul_assign(&mut self, rhs: f32) {
        self.as_flattened_mut().iter_mut().for_each(|x| *x *= rhs);
    }
}

/// By-value [`*=`](MulAssign): scale the superposition, e.g. for weighted
/// merges of whole accumulators like `a * 0.7 + b * 0.3`.
impl<const N: usize> Mul<f32> for FloatAcc<N> {
    type Output = Self;
    fn mul(mut self, rhs: f32) -> Self::Output {
        self *= rhs;
        self
    }
}

/// Threshold counts back to a packed [`BinaryHV`]: negative -> 0, else -> 1.
/// Ties (a count of exactly 0.0, or a NaN — `NaN < 0.0` is false) break
/// toward 1, matching [`BinaryHV::majority`]. The `f32` analog of
/// [`From<IntegerHV<N>> for BinaryHV<N>`](crate::IntegerHV), which uses the
/// i32 sign bit; floats have no sign-bit trick, so this compares directly.
impl<const N: usize> From<FloatAcc<N>> for BinaryHV<N> {
    fn from(value: FloatAcc<N>) -> Self {
        let mut out = [0u32; N];
        // An all-zero accumulator held no votes — thresholding it would break
        // every tie toward 1 and yield the all-ones anti-identity. Empty
        // superpositions finish to the XOR identity (all zeros) instead,
        // matching `Bundle::bundle(&[])` and the FHRR empty finish.
        let mut empty = true;
        for (w, chunk) in out.iter_mut().zip(value.as_flattened().chunks_exact(32)) {
            for (i, &v) in chunk.iter().enumerate() {
                if v != 0.0 {
                    empty = false;
                }
                *w |= ((v < 0.0) as u32 ^ 1) << i;
            }
        }
        if empty {
            Self::default()
        } else {
            Self(out)
        }
    }
}
