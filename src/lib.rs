mod binary;
mod fhrr;
mod float;
mod integer;

pub use binary::BinaryHV;
pub use fhrr::{FhrrAcc, FhrrHV};
pub use float::FloatAcc;
pub use integer::IntegerHV;

/// The core VSA algebra: bind, unbind, permute, and compare hypervectors.
///
/// Implementors are the *normalized* representation (e.g. packed binary bits).
/// Superposition is deliberately absent here — accumulating many vectors is a
/// distinct operation that streams through an [`Accumulator`], exposed via the
/// [`Bundle`] extension trait.
pub trait Hypervector: Sized + Clone {
    /// Logical dimensionality: the number of bits (binary) or elements the
    /// vector spans.
    const DIMS: usize;

    /// A fresh, uniformly random hypervector.
    fn random() -> Self;

    /// The identity element for [`bind`](Hypervector::bind), i.e. the value for
    /// which `x.bind(&Self::identity())` is `x`.
    fn identity() -> Self;

    /// Bind (⊗): a reversible association. The result is dissimilar to both
    /// inputs, yet binding preserves the similarity structure between them.
    fn bind(&self, other: &Self) -> Self;

    /// Undo a [`bind`](Hypervector::bind). For self-inverse representations
    /// (XOR) this is identical to `bind`, but it names the intent explicitly.
    fn unbind(&self, other: &Self) -> Self;

    /// Permute (ρ): a quasi-orthogonalizing cyclic shift, used to encode order
    /// or protect a binding. Signed, so `permute(-n)` inverts `permute(n)`.
    fn permute(&self, shift: i32) -> Self;

    /// Similarity in `[-1.0, 1.0]`. Binary agreement lands in `[0.0, 1.0]`
    /// (1.0 identical, 0.5 orthogonal, 0.0 opposite); cosine-style metrics may
    /// go negative.
    fn similarity(&self, other: &Self) -> f64;

    /// Serialize to a raw little-endian byte representation. The length is
    /// fixed per type, so loading an equal-length slice round-trips exactly.
    fn to_bytes(&self) -> Vec<u8>;

    /// Reconstruct from bytes produced by [`to_bytes`](Hypervector::to_bytes).
    /// Panics on a length that does not match this type's representation.
    fn from_bytes(bytes: &[u8]) -> Self;
}

/// Superposition (⊕): fold many hypervectors into one that stays similar to
/// each input. Bundling routes through an [`Accumulator`], so it streams and
/// never panics on an empty slice.
pub trait Bundle: Hypervector {
    /// The accumulator that sums vectors before normalizing back to `Self`.
    type Acc: Accumulator<Self>;

    /// Bundle a slice of hypervectors. An empty slice yields
    /// [`identity`](Hypervector::identity).
    fn bundle(items: &[Self]) -> Self {
        if items.is_empty() {
            return Self::identity();
        }
        let mut acc = Self::Acc::default();
        for hv in items {
            acc.add(hv);
        }
        acc.finish()
    }
}

/// A running superposition of `T`s: fold vectors in with [`add`](Accumulator::add),
/// then [`finish`](Accumulator::finish) to normalize back into a single `T`.
///
/// This is where the integer count representation lives relative to the packed
/// binary one — an accumulator *is* the unthresholded bundle.
pub trait Accumulator<T>: Default {
    /// Fold one hypervector into the running total.
    fn add(&mut self, hv: &T);

    /// Normalize the accumulated total back into a single hypervector.
    fn finish(self) -> T;
}

#[cfg(test)]
mod fhrr_property_tests;
#[cfg(test)]
mod hdc_property_tests;
