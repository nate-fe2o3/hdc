use rand::prelude::*;
use std::{
    array,
    ops::{Add, AddAssign, Deref, DerefMut, Sub, SubAssign},
};

use crate::{Accumulator, BinaryHV};

/// The per-bit count superposition behind [`BinaryHV`]: the unthresholded
/// bundle, one `i32` per bit.
///
/// The counts live on the heap (`Box`) rather than inline. At `N = 512` the
/// backing array is 64 KB — 32× a packed `BinaryHV` — so keeping it inline made
/// every by-value op (`bind`, `Add`, `clone`, a parallel `reduce` combine) a
/// 64 KB stack frame, which overflows the ~2 MB stacks of worker threads. Boxed,
/// a moved or cloned accumulator is an 8-byte pointer on the stack; the payload
/// only ever touches the heap. The const generic `N` still ties the dimension
/// to [`BinaryHV<N>`] at the type level.
#[repr(transparent)]
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct IntegerHV<const N: usize>(pub Box<[[i32; 32]; N]>);

impl<const N: usize> IntegerHV<N> {
    pub fn zeros() -> IntegerHV<N> {
        Self(Box::new([[0i32; 32]; N]))
    }

    pub fn new() -> IntegerHV<N> {
        let mut rng = rand::rng();
        let arr: [[bool; 32]; N] = rng.random();
        let thresh = arr.map(|a| a.map(|b| if b { 1 } else { -1 }));
        Self(Box::new(thresh))
    }

    pub fn multi(num: usize) -> Vec<IntegerHV<N>> {
        (0..num).map(|_| IntegerHV::new()).collect()
    }

    /// Elementwise combine with `rhs` under `op`. The fixed-size
    /// `array::from_fn` keeps every bound static, so the compiler can unroll
    /// and auto-vectorize the inner loop (no heap, no `try_into` round-trip).
    fn zip_map(&self, rhs: &Self, op: impl Fn(i32, i32) -> i32) -> Self {
        Self(Box::new(array::from_fn(|x| {
            array::from_fn(|y| op(self.0[x][y], rhs.0[x][y]))
        })))
    }

    /// Bind by a normalized vector: negate each count wherever `rhs` has a 1
    /// bit, matching [`BinaryHV`]'s XOR `bind` convention (XOR with 1 flips the
    /// bit, which negates its ±1 phasor; XOR with 0 — the identity — keeps
    /// it). Magnitudes are preserved and binding distributes *exactly* over
    /// the superposition — `(A + B).bind(&c)` equals `A.bind(&c) + B.bind(&c)`
    /// — the integer analog of [`FhrrAcc::bind`](crate::FhrrAcc::bind), with
    /// the unit-magnitude operand enforced by the type.
    pub fn bind(&self, rhs: &BinaryHV<N>) -> Self {
        let mut out = self.clone();
        for (w, chunk) in rhs.iter().zip(out.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v *= 1 - ((((w >> i) & 1) as i32) << 1);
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
    /// set), usually avoided. The integer analog of
    /// [`FloatAcc::bind_acc`](crate::FloatAcc::bind_acc) and
    /// [`FhrrAcc::bind_acc`](crate::FhrrAcc::bind_acc). There is no
    /// accumulator-operand *unbind*: integer counts have no division.
    ///
    /// The elementwise product is *negated*: the ±1 lift maps a bit to `2b-1`,
    /// but XOR-bind negates on a 1-bit (`1-2b`), so the raw product of two lift
    /// signs is the sign of their XNOR — the negation of the XOR this crate
    /// binds by. Products grow as roughly the square of the counts, so this
    /// uses `saturating_mul` to stay panic-free — a product past `i32::MAX`
    /// clamps rather than wrapping. Decayed accumulators (see
    /// [`div_ceil`](Self::div_ceil)) keep counts far below that; the float
    /// representations avoid the ceiling entirely.
    pub fn bind_acc(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a.saturating_mul(b).saturating_neg())
    }

    /// Cosine similarity against a normalized [`BinaryHV`], in `[-1.0, 1.0]`.
    /// The retrieval query — raw count accumulator against a codebook entry —
    /// weighted by the counts, so lopsided votes count for more and cancelled
    /// (zero) positions contribute nothing.
    ///
    /// Identical to lifting `unit` into an accumulator and comparing via
    /// [`similarity`](Self::similarity), but in one pass with no temporary: a
    /// ±1 vector's norm is exactly `sqrt(BITS)`. The integer analog of
    /// [`FhrrAcc::similarity_to`](crate::FhrrAcc::similarity_to). NaN if the
    /// accumulator is all zeros.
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
                    .map(|(i, &v)| v as i64 * (2 * ((w >> i) & 1) as i64 - 1))
                    .sum::<i64>()
            })
            .sum::<i64>() as f32;
        dot / (self.norm() * (BinaryHV::<N>::BITS as f32).sqrt())
    }

    pub fn similarity(&self, rhs: &Self) -> f32 {
        let numerator = self
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| x as i64 * y as i64)
                    .sum::<i64>()
            })
            .sum::<i64>() as f32;
        numerator / (self.norm() * rhs.norm())
    }

    /// Euclidean (L2) norm of the flattened counts.
    fn norm(&self) -> f32 {
        (self
            .iter()
            .map(|x| x.iter().map(|&y| (y as i64).pow(2)).sum::<i64>())
            .sum::<i64>() as f32)
            .sqrt()
    }

    /// Elementwise ceiling division of the counts: the integer analog of
    /// scaling a [`FhrrAcc`](crate::FhrrAcc) by `1.0 / rhs` — decay the whole
    /// superposition so later adds outvote what came before, e.g.
    /// `acc = acc.div_ceil(4)` before each batch of `+=`.
    ///
    /// Ceiling rounds toward positive infinity, so the decay is biased the
    /// same direction as the crate's ties-toward-1 rule: a positive count
    /// never decays below 1 (old positive evidence lingers at unit weight),
    /// while a negative count of the same magnitude can reach 0. Panics if
    /// `rhs` is zero.
    pub fn div_ceil(&self, rhs: i32) -> Self {
        // Signed `i32::div_ceil` is still unstable (int_roundings), so roll
        // it: `/` truncates toward zero, which already IS the ceiling for
        // negative exact quotients; bump by one when a remainder was dropped
        // from a positive quotient (signs of remainder and divisor agree).
        let mut out = self.clone();
        for v in out.as_flattened_mut() {
            let (q, r) = (*v / rhs, *v % rhs);
            *v = if r != 0 && (r > 0) == (rhs > 0) {
                q + 1
            } else {
                q
            };
        }
        out
    }

    /// Collapse each count to `±1`: negative -> -1, otherwise -> 1. Ties
    /// (a count of 0) break toward 1, matching [`BinaryHV::majority`] and the
    /// `IntegerHV -> BinaryHV` threshold.
    pub fn threshold(&mut self) {
        self.iter_mut()
            .for_each(|x| *x = x.map(|a| if a < 0 { -1 } else { 1 }));
    }
}

impl<const N: usize> Default for IntegerHV<N> {
    fn default() -> Self {
        Self::zeros()
    }
}

/// An `IntegerHV` is the unthresholded superposition of `BinaryHV`s: each `add`
/// folds `±1` per bit into the running counts, and `finish` thresholds those
/// counts back to a packed binary vector (ties break toward 1, matching
/// [`BinaryHV::majority`]).
impl<const N: usize> Accumulator<BinaryHV<N>> for IntegerHV<N> {
    fn add(&mut self, hv: &BinaryHV<N>) {
        *self += *hv;
    }

    fn finish(self) -> BinaryHV<N> {
        self.into()
    }
}

impl<const N: usize> Deref for IntegerHV<N> {
    type Target = [[i32; 32]; N];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<const N: usize> DerefMut for IntegerHV<N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<const N: usize> From<BinaryHV<N>> for IntegerHV<N> {
    fn from(value: BinaryHV<N>) -> Self {
        let mut out = [[0i32; 32]; N];
        for (w, chunk) in value
            .iter()
            .zip(out.as_flattened_mut().chunks_exact_mut(32))
        {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = 2 * ((w >> i) & 1) as i32 - 1;
            }
        }
        Self(Box::new(out))
    }
}

impl<const N: usize> Add for IntegerHV<N> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        self.zip_map(&rhs, |a, b| a + b)
    }
}

impl<const N: usize> Sub for IntegerHV<N> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        self.zip_map(&rhs, |a, b| a - b)
    }
}

impl<const N: usize> AddAssign<BinaryHV<N>> for IntegerHV<N> {
    fn add_assign(&mut self, rhs: BinaryHV<N>) {
        for (w, chunk) in rhs.iter().zip(self.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v += ((((w >> i) & 1) as i32) << 1) - 1;
            }
        }
    }
}

/// Merge another accumulator into this one in place: add the two count tensors
/// elementwise. Unlike the by-value [`Add`], this materializes no result, so a
/// full 64 KB accumulator never crosses a stack frame — the way to combine
/// per-thread partial superpositions in a parallel `reduce`
/// (`|mut a, b| { a += &b; a }`) without overflowing a worker's small stack.
impl<const N: usize> AddAssign<&IntegerHV<N>> for IntegerHV<N> {
    fn add_assign(&mut self, rhs: &IntegerHV<N>) {
        for (a, b) in self.as_flattened_mut().iter_mut().zip(rhs.as_flattened()) {
            *a += *b;
        }
    }
}

/// Un-bundle: exactly remove a previously added vector from the superposition
/// by subtracting its ±1 phasor, restoring the counts as if it were never
/// bundled. The integer analog of [`FhrrAcc`](crate::FhrrAcc)'s `-=`; like it,
/// this only exists in accumulator space — thresholding to [`BinaryHV`]
/// discards the counts that make exact removal possible.
impl<const N: usize> SubAssign<BinaryHV<N>> for IntegerHV<N> {
    fn sub_assign(&mut self, rhs: BinaryHV<N>) {
        for (w, chunk) in rhs.iter().zip(self.as_flattened_mut().chunks_exact_mut(32)) {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v -= ((((w >> i) & 1) as i32) << 1) - 1;
            }
        }
    }
}

impl<const N: usize> From<IntegerHV<N>> for BinaryHV<N> {
    fn from(value: IntegerHV<N>) -> Self {
        let mut out = [0u32; N];
        // An all-zero accumulator held no votes — thresholding it would break
        // every tie toward 1 and yield the all-ones anti-identity. Empty
        // superpositions finish to the XOR identity (all zeros) instead,
        // matching `Bundle::bundle(&[])` and the FHRR empty finish.
        let mut empty = true;
        for (w, chunk) in out.iter_mut().zip(value.as_flattened().chunks_exact(32)) {
            for (i, &v) in chunk.iter().enumerate() {
                if v != 0 {
                    empty = false;
                }
                // Threshold count `v` at zero: negative -> 0, else -> 1. The
                // sign bit is 1 exactly when v < 0, so inverting it breaks
                // ties (v == 0) toward 1.
                *w |= ((v as u32 >> 31) ^ 1) << i;
            }
        }
        if empty {
            Self::default()
        } else {
            Self(out)
        }
    }
}
