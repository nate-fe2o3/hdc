use rand::prelude::*;
use rustfft::{FftPlanner, num_complex::Complex};
use std::{
    array,
    cell::RefCell,
    f32::consts::{PI, TAU},
    ops::{Add, AddAssign, Deref, DerefMut, Mul, MulAssign, Sub, SubAssign},
};

use crate::{Accumulator, Bundle, Hypervector};

thread_local! {
    /// One [`FftPlanner`] per thread, reused across all calls. The planner
    /// caches each `(length, direction)` plan it builds (twiddle factors and
    /// algorithm selection), so only the first FFT of a given size on a given
    /// thread pays the planning cost. Thread-local rather than a shared static
    /// so parallel `rayon` workers never contend on a lock.
    static PLANNER: RefCell<FftPlanner<f32>> = RefCell::new(FftPlanner::new());
}

/// Wrap a phase angle into `[-PI, PI)`. Cheap enough to run on every bind,
/// which keeps repeated binding from walking phases out of float precision.
fn wrap(theta: f32) -> f32 {
    (theta + PI).rem_euclid(TAU) - PI
}

/// A Fourier Holographic Reduced Representation (FHRR) hypervector: `D`
/// complex phasors of unit magnitude, stored as their phase angles in radians.
///
/// Every element is a unit phasor, so the magnitude channel carries no
/// information and is not stored: binding is elementwise phase addition,
/// unbinding is subtraction, and the unit-magnitude invariant can never
/// drift. Magnitude only becomes meaningful under superposition, which is
/// exactly what [`FhrrAcc`] holds — this type is the *normalized* form, for
/// codebooks and binding operands.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FhrrHV<const D: usize = 1024>(pub [f32; D]);

impl<const D: usize> FhrrHV<D> {
    pub fn new() -> Self {
        let mut rng = rand::rng();
        Self(array::from_fn(|_| rng.random_range(-PI..PI)))
    }

    pub fn multi(num: usize) -> Vec<FhrrHV<D>> {
        (0..num).map(|_| FhrrHV::new()).collect()
    }

    /// Elementwise combine with `rhs` under `op`, wrapping each result back
    /// into `[-PI, PI)`. The fixed-size `array::from_fn` keeps every bound
    /// static, so the compiler can unroll and auto-vectorize the inner loop.
    fn zip_map(&self, rhs: &Self, op: impl Fn(f32, f32) -> f32) -> Self {
        Self(array::from_fn(|i| wrap(op(self.0[i], rhs.0[i]))))
    }

    /// Fractional power binding: scale every phase by `exponent`. `x.pow(2.0)`
    /// equals `x.bind(&x)` and `x.pow(0.0)` is the identity, but `exponent`
    /// ranges over all of `f32` — binary representations have no analog.
    ///
    /// Encoding a continuous value `t` as `base.pow(t)` gives a smooth
    /// similarity kernel: for uniform random phases,
    /// `sim(base.pow(t1), base.pow(t2)) ~ sinc(|t1 - t2| * PI)`, decaying from
    /// 1.0 at `t1 == t2` to ~0 at `|t1 - t2| >= 1`.
    pub fn pow(&self, exponent: f32) -> Self {
        Self(array::from_fn(|i| wrap(self.0[i] * exponent)))
    }

    /// Build `n` hypervectors representing an ordered numeric range via
    /// fractional power binding.
    ///
    /// `out[i] = base.pow(i / (n - 1))` for a fresh random `base`, so level 0
    /// is `base` itself and the top level is `base.pow(1.0)`. Each step is a
    /// fractional bind: `out[i + 1] = out[i].bind(&out[1])`. For uniform
    /// random phases the expected similarity between levels `i` and `j` is
    /// `sinc(|i - j| * PI / (n - 1))`, so similarity to level 0 decreases
    /// monotonically with distance and the top level is orthogonal to level 0
    /// in expectation — the FHRR analog of the binary complement in
    /// [`BinaryHV::range`](crate::BinaryHV::range). Unlike binary, fractional
    /// exponents admit any number of levels; there is no `BITS + 1` cap, only
    /// the practical limit that adjacent levels become near-identical as `n`
    /// grows.
    pub fn range(n: usize) -> Vec<FhrrHV<D>> {
        assert!(n > 0, "range needs at least one hypervector");
        let base = Self::new();
        let steps = n - 1;
        if steps == 0 {
            return vec![base];
        }
        (0..n)
            .map(|i| base.pow(i as f32 / steps as f32))
            .collect()
    }
}

impl<const D: usize> Default for FhrrHV<D> {
    fn default() -> Self {
        Self([0.0; D])
    }
}

impl<const D: usize> Deref for FhrrHV<D> {
    type Target = [f32; D];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<const D: usize> DerefMut for FhrrHV<D> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl<const D: usize> Hypervector for FhrrHV<D> {
    const DIMS: usize = D;

    fn random() -> Self {
        Self::new()
    }

    /// All phases 0, i.e. the complex vector of all `1 + 0i`.
    fn identity() -> Self {
        Self::default()
    }

    /// Complex multiplication of unit phasors: elementwise phase addition.
    fn bind(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a + b)
    }

    /// Multiplication by the conjugate: elementwise phase subtraction. Unlike
    /// XOR this is an exact inverse distinct from `bind`.
    fn unbind(&self, other: &Self) -> Self {
        self.zip_map(other, |a, b| a - b)
    }

    fn permute(&self, shift: i32) -> Self {
        let mut out = self.0;
        out.rotate_right(shift.rem_euclid(D as i32) as usize);
        Self(out)
    }

    /// `Re(<a, conj(b)>) / D`: the mean of `cos(a_i - b_i)`. 1.0 identical,
    /// 0.0 orthogonal, -1.0 opposite — note orthogonal is 0.0 here, not the
    /// 0.5 of the binary convention.
    fn similarity(&self, other: &Self) -> f64 {
        self.0
            .iter()
            .zip(&other.0)
            .map(|(a, b)| f64::from(a - b).cos())
            .sum::<f64>()
            / D as f64
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(D * 4);
        for phase in self.0.iter() {
            out.extend_from_slice(&phase.to_le_bytes());
        }
        out
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut chunks = bytes.chunks_exact(4);
        let phases = array::from_fn(|_| {
            f32::from_le_bytes(chunks.next().unwrap().try_into().unwrap())
        });
        assert!(chunks.remainder().is_empty());
        Self(phases)
    }
}

impl<const D: usize> Bundle for FhrrHV<D> {
    /// The default streaming `bundle` body is already optimal for FHRR: the
    /// complex sum is the only algorithm, there is no bit-sliced shortcut.
    type Acc = FhrrAcc<D>;
}

/// The complex accumulator behind [`FhrrHV`]: the unnormalized,
/// magnitude-carrying superposition, split into real and imaginary parts.
///
/// This is to `FhrrHV` what [`IntegerHV`](crate::IntegerHV) is to
/// [`BinaryHV`](crate::BinaryHV): the unthresholded bundle. Each element's
/// phase is the consensus direction of the summed inputs and its magnitude is
/// the strength of that consensus, so [`similarity`](Self::similarity) against
/// the raw accumulator is confidence-weighted. Superposition here is exact and
/// linear — `-=` removes a previously added vector as if it were never bundled.
///
/// Binding operands stay unit-magnitude by construction: [`bind`](Self::bind)
/// and [`unbind`](Self::unbind) take a [`FhrrHV`], which rotates phases
/// without disturbing magnitudes and keeps unbind an exact inverse of bind.
///
/// The two component arrays live on the heap (`Box`) rather than inline, so a
/// moved or cloned accumulator is a pair of pointers on the stack instead of
/// `2 * D` floats. This keeps by-value ops and parallel `reduce` combines off
/// worker-thread stacks — the same reason [`IntegerHV`](crate::IntegerHV) is
/// boxed — and matters as `D` grows (at `D = 8192` each component is 32 KB).
#[derive(Clone, Debug, PartialEq)]
pub struct FhrrAcc<const D: usize> {
    pub re: Box<[f32; D]>,
    pub im: Box<[f32; D]>,
}

impl<const D: usize> FhrrAcc<D> {
    /// Elementwise combine with `rhs` under `op`, applied to both the real and
    /// imaginary parts.
    fn zip_map(&self, rhs: &Self, op: impl Fn(f32, f32) -> f32) -> Self {
        Self {
            re: Box::new(array::from_fn(|i| op(self.re[i], rhs.re[i]))),
            im: Box::new(array::from_fn(|i| op(self.im[i], rhs.im[i]))),
        }
    }

    fn zip_map_mut(&mut self, rhs: Self, op: impl Fn(&mut f32, f32)) {
        self.re
            .iter_mut()
            .zip(rhs.re.into_iter())
            .for_each(|(a, b)| op(a, b));
        self.im
            .iter_mut()
            .zip(rhs.im.into_iter())
            .for_each(|(a, b)| op(a, b));
    }

    pub fn inner(&self, rhs: &Self) -> f32 {
        self.re
            .iter()
            .zip(rhs.re.iter())
            .map(|(x, y)| *x * *y)
            .sum::<f32>()
            + self
                .im
                .iter()
                .zip(rhs.im.iter())
                .map(|(x, y)| *x * *y)
                .sum::<f32>()
    }

    /// Rotate every element by `sign * unit`'s phase (complex multiplication
    /// by a unit phasor). Magnitudes are untouched, which is what keeps
    /// bind/unbind exact inverses on the accumulator.
    fn rotated(&self, unit: &FhrrHV<D>, sign: f32) -> Self {
        let mut out = Self::default();
        let dst = out.re.iter_mut().zip(out.im.iter_mut());
        let src = self.re.iter().zip(self.im.iter());
        for (((or, oi), (re, im)), phase) in dst.zip(src).zip(unit.iter()) {
            let (s, c) = (sign * phase).sin_cos();
            *or = re * c - im * s;
            *oi = re * s + im * c;
        }
        out
    }

    /// Bind by a unit-magnitude vector. Distributes *exactly* over the
    /// superposition: `acc(a, b).bind(&c)` equals `acc(a.bind(&c), b.bind(&c))`,
    /// confidence magnitudes carried along intact.
    pub fn bind(&self, unit: &FhrrHV<D>) -> Self {
        self.rotated(unit, 1.0)
    }

    /// Leaky ReLU on the superposition's confidence, applied to the magnitude
    /// channel: wherever the real part is negative — the consensus phasor
    /// points at the -1 direction on the real axis — both components are
    /// scaled down by the leaky slope, so the phase (the encoded value)
    /// survives exactly and only the confidence is squashed. Elements with a
    /// non-negative real part pass through untouched.
    ///
    /// The real axis is the reference direction for "negative evidence", the
    /// FHRR analog of a negative count in
    /// [`IntegerHV`](crate::IntegerHV): a negative real part says the votes
    /// at this position came out against the +1 direction, so that
    /// contribution is suspect. Scaling both components together — rather than
    /// the real part alone — preserves the phase, keeping the cleanup from
    /// corrupting later [`similarity_to`](Self::similarity_to) queries.
    pub fn leaky_relu(&self) -> Self {
        self.scale_negative_real(0.25)
    }

    /// Undo a [`leaky_relu`](Self::leaky_relu): restore the elements it
    /// squashed to full strength. Phases are preserved on the way in and out,
    /// so the pair is an exact inverse up to float rounding. Only invert what
    /// `leaky_relu` squashed — an untouched negative-real element would be
    /// blown up 4x.
    pub fn inverse_leaky_relu(&self) -> Self {
        self.scale_negative_real(1.0 / 0.25)
    }

    /// Undo a [`leaky_relu`](Self::leaky_relu): restore the elements it
    /// squashed to full strength. Phases are preserved on the way in and out,
    /// so the pair is an exact inverse up to float rounding. Only invert what
    /// `leaky_relu` squashed — an untouched negative-real element would be
    /// blown up 100x.
    pub fn leaky_relu_backward(&self, forward_input: &Self) -> Self {
        let mut out = self.clone();
        for ((re, im), fwd_re) in out
            .re
            .iter_mut()
            .zip(out.im.iter_mut())
            .zip(forward_input.re.iter())
        {
            if *fwd_re < 0.0 {
                *re *= 0.25;
                *im *= 0.25;
            }
        }
        out
    }

    /// Multiply both components by `slope` wherever the real part is
    /// negative. Scaling both together is what preserves the phase: `atan2`
    /// is invariant to a positive scale of its inputs.
    fn scale_negative_real(&self, slope: f32) -> Self {
        let mut out = self.clone();
        for (re, im) in out.re.iter_mut().zip(out.im.iter_mut()) {
            if *re < 0.0 {
                *re *= slope;
                *im *= slope;
            }
        }
        out
    }

    /// Undo a [`bind`](Self::bind): rotate by the conjugate. Querying a role
    /// out of an accumulated set of role-filler pairs leaves the filler's
    /// phasors at full confidence plus low-magnitude crosstalk.
    pub fn unbind(&self, unit: &FhrrHV<D>) -> Self {
        self.rotated(unit, -1.0)
    }

    /// Conjugate every element: negate the imaginary parts, which flips the
    /// sign of each phase. Self-inverse and exact (double negation), and
    /// distributes over the superposition — `conj(Σ aᵢ)` is `Σ conj(aᵢ)`.
    /// It swaps bind direction on the accumulator: `acc.bind(&u).conjugate()`
    /// equals `acc.conjugate().unbind(&u)`. Magnitudes are untouched, so
    /// similarity scores against a fixed unit phasor are unchanged while the
    /// query direction is mirrored.
    pub fn conjugate(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: Box::new(array::from_fn(|i| -self.im[i])),
        }
    }

    /// Bind by another accumulator: elementwise complex multiplication
    /// (magnitudes multiply, phases add). By distributivity of bind over
    /// superposition this is the bundle of *all* pairwise bindings of the two
    /// sides' members — if `self` holds `Σ aᵢ` and `other` holds `Σ bⱼ`, the
    /// result holds `Σᵢⱼ aᵢ ⊗ bⱼ`. Each element's magnitude is the product of
    /// the two consensus strengths.
    ///
    /// This generalizes [`bind`](Self::bind), which is the special case where
    /// `other` is a single unit vector (magnitude 1, so magnitudes are left
    /// untouched). Unlike that unit-operand bind, the N×M cross-terms raise the
    /// noise floor, so it is the "binding two bundles" operation — occasionally
    /// useful (distributing a query set over a memory set), usually avoided.
    /// The FHRR analog of [`IntegerHV::bind_acc`](crate::IntegerHV::bind_acc)
    /// and [`FloatAcc::bind_acc`](crate::FloatAcc::bind_acc). There is no
    /// accumulator-operand *unbind*: complex division by another accumulator
    /// blows up on its near-zero (cancelled) elements.
    pub fn bind_acc(&self, other: &Self) -> Self {
        Self {
            re: Box::new(array::from_fn(|i| {
                self.re[i] * other.re[i] - self.im[i] * other.im[i]
            })),
            im: Box::new(array::from_fn(|i| {
                self.re[i] * other.im[i] + self.im[i] * other.re[i]
            })),
        }
    }

    /// Run a complex DFT over the elements, treating `(re, im)` as one complex
    /// vector. Shared body of [`forward_fft`](Self::forward_fft) and
    /// [`backward_fft`](Self::backward_fft); `scale` is applied to every output
    /// element (`1.0` forward, `1/D` inverse).
    fn transform(&self, inverse: bool, scale: f32) -> Self {
        let fft = PLANNER.with_borrow_mut(|p| {
            if inverse {
                p.plan_fft_inverse(D)
            } else {
                p.plan_fft_forward(D)
            }
        });
        let mut buf: Vec<Complex<f32>> = self
            .re
            .iter()
            .zip(self.im.iter())
            .map(|(&re, &im)| Complex::new(re, im))
            .collect();
        fft.process(&mut buf);
        Self {
            re: Box::new(array::from_fn(|i| buf[i].re * scale)),
            im: Box::new(array::from_fn(|i| buf[i].im * scale)),
        }
    }

    /// Forward DFT of the complex superposition, `exp(-2πi·kn/D)` convention,
    /// scaled by `1/√D`.
    ///
    /// This is the **unitary** normalization: the total `1/D` is split evenly
    /// between forward and backward, so each transform is norm-preserving
    /// ([`norm`](Self::norm) and [`similarity`](Self::similarity) survive it)
    /// while the two stay exact inverses of each other.
    ///
    /// FHRR is the *frequency-domain* face of Holographic Reduced
    /// Representations: elementwise complex multiplication here — the whole of
    /// [`bind`](Self::bind) and [`bind_acc`](Self::bind_acc) — is circular
    /// convolution in the spatial domain. [`backward_fft`](Self::backward_fft)
    /// crosses to that spatial view and this crosses back, so the two let FHRR
    /// accumulators interoperate with spatial HRR representations and with
    /// anything that reasons about the impulse response directly. The pair
    /// round-trips to the identity: `a.forward_fft().backward_fft()`
    /// reconstructs `a` within f32 tolerance.
    ///
    /// Note the spatial image is *complex*: a real-valued spatial HRR vector
    /// requires the frequency vector to be conjugate-symmetric
    /// (`X[D-k] = conj(X[k])`), which FHRR's arbitrary phases do not satisfy
    /// and this transform does not enforce.
    ///
    /// Under the unitary scaling the convolution theorem carries a `√D` factor:
    /// `forward_fft(circconv(a, b)) == √D · forward_fft(a).bind_acc(&forward_fft(b))`.
    pub fn forward_fft(&self) -> Self {
        self.transform(false, 1.0 / (D as f32).sqrt())
    }

    /// Inverse DFT of the complex superposition, scaled by `1/√D` — the
    /// **unitary** counterpart of [`forward_fft`](Self::forward_fft) and its
    /// exact inverse. Both directions carry the same `1/√D`, so each is
    /// norm-preserving. See [`forward_fft`](Self::forward_fft) for the
    /// frequency/spatial bridge these two implement; the result is complex,
    /// not a real-valued HRR vector, unless conjugate symmetry was enforced
    /// upstream.
    pub fn backward_fft(&self) -> Self {
        self.transform(true, 1.0 / (D as f32).sqrt())
    }

    /// Cyclically rotate the elements, carrying magnitudes along.
    pub fn permute(&self, shift: i32) -> Self {
        let n = shift.rem_euclid(D as i32) as usize;
        let mut out = self.clone();
        out.re.rotate_right(n);
        out.im.rotate_right(n);
        out
    }

    /// Cosine similarity in `[-1.0, 1.0]`, confidence-weighted: near-cancelled
    /// (low-magnitude) elements contribute almost nothing, so retrieval
    /// against the raw accumulator is cleaner than against its normalized
    /// form. NaN if either side is all zeros.
    pub fn similarity(&self, rhs: &Self) -> f32 {
        let dot = self
            .re
            .iter()
            .zip(rhs.re.iter())
            .chain(self.im.iter().zip(rhs.im.iter()))
            .map(|(a, b)| a * b)
            .sum::<f32>();
        dot / (self.norm() * rhs.norm())
    }

    /// Fold `hv` into the superposition with a scalar `weight`: the vector
    /// casts `weight` votes. Superposition is linear, so this composes exactly
    /// with everything else — `add_weighted(&v, 2.0)` equals adding `v` twice,
    /// `weight` 0.0 is a no-op, and a negative weight repels (weight -1.0 is
    /// `-=`). Un-bundling a weighted entry means subtracting with the *same*
    /// weight.
    ///
    /// Feeding [`similarity_to`](Self::similarity_to) scores back in as
    /// weights gives soft, similarity-gated re-bundling (a cleanup/attention
    /// step). Snapshot all the scores *before* the first weighted add — each
    /// add shifts the accumulator that later scores would be measured against.
    pub fn add_weighted(&mut self, hv: &FhrrHV<D>, weight: f32) {
        for ((re, im), phase) in self.re.iter_mut().zip(self.im.iter_mut()).zip(hv.iter()) {
            let (s, c) = phase.sin_cos();
            *re += weight * c;
            *im += weight * s;
        }
    }

    /// Cosine similarity against a normalized [`FhrrHV`], in `[-1.0, 1.0]`.
    /// This is the everyday retrieval query — raw bundle against a codebook
    /// entry — and is confidence-weighted like [`similarity`](Self::similarity):
    /// near-cancelled elements contribute almost nothing.
    ///
    /// Identical to lifting `unit` into an accumulator and comparing, but in
    /// one pass with no temporary: a unit vector's norm is exactly `sqrt(D)`.
    /// NaN if the accumulator is all zeros.
    pub fn similarity_to(&self, unit: &FhrrHV<D>) -> f32 {
        // Re(<self, conj(unit)>): project each complex element onto the unit
        // phasor's direction.
        let dot = self
            .re
            .iter()
            .zip(self.im.iter())
            .zip(unit.iter())
            .map(|((re, im), phase)| {
                let (s, c) = phase.sin_cos();
                re * c + im * s
            })
            .sum::<f32>();
        dot / (self.norm() * (D as f32).sqrt())
    }

    /// Euclidean (L2) norm over the complex elements.
    pub fn norm(&self) -> f32 {
        self.re
            .iter()
            .zip(self.im.iter())
            .map(|(re, im)| re * re + im * im)
            .sum::<f32>()
            .sqrt()
    }
}

impl<const D: usize> Default for FhrrAcc<D> {
    fn default() -> Self {
        Self {
            re: Box::new([0.0; D]),
            im: Box::new([0.0; D]),
        }
    }
}

/// A `FhrrAcc` is the unnormalized superposition of `FhrrHV`s: each `add`
/// folds a vector's unit phasors into the running complex sums, and `finish`
/// normalizes back to phases. Ties (a fully cancelled element) collapse to
/// the identity phase via `atan2(0, 0) == 0`, the FHRR analog of the binary
/// ties-toward-1 rule.
impl<const D: usize> Accumulator<FhrrHV<D>> for FhrrAcc<D> {
    fn add(&mut self, hv: &FhrrHV<D>) {
        *self += *hv;
    }

    fn finish(self) -> FhrrHV<D> {
        self.into()
    }
}

impl<const D: usize> From<FhrrHV<D>> for FhrrAcc<D> {
    fn from(value: FhrrHV<D>) -> Self {
        let mut acc = Self::default();
        acc += value;
        acc
    }
}

/// Normalize: keep each element's phase, discard its magnitude. This is the
/// lossy step — the FHRR analog of thresholding an
/// [`IntegerHV`](crate::IntegerHV) — so convert only when the superposition
/// is settled.
impl<const D: usize> From<FhrrAcc<D>> for FhrrHV<D> {
    fn from(value: FhrrAcc<D>) -> Self {
        Self(array::from_fn(|i| value.im[i].atan2(value.re[i])))
    }
}

impl<const D: usize> Add for FhrrAcc<D> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        self.zip_map(&rhs, |a, b| a + b)
    }
}

impl<const D: usize> Sub for FhrrAcc<D> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        self.zip_map(&rhs, |a, b| a - b)
    }
}

/// Scale the whole superposition: multiply every element's magnitude by
/// `rhs`, phases untouched. A positive scale is invisible to queries on the
/// accumulator alone (cosine similarity is scale-invariant and `finish` reads
/// only phases) — it matters *relative to later adds*: `acc *= 0.9` before
/// each batch of adds gives exponential decay, so recent vectors outvote old
/// ones. Scaling by 0.0 empties the superposition; a negative scale flips
/// every phasor (adds PI to every phase).
impl<const D: usize> MulAssign<f32> for FhrrAcc<D> {
    fn mul_assign(&mut self, rhs: f32) {
        self.re
            .iter_mut()
            .chain(self.im.iter_mut())
            .for_each(|x| *x *= rhs);
    }
}

/// By-value [`*=`](MulAssign): scale the superposition, e.g. for weighted
/// merges of whole accumulators like `a * 0.7 + b * 0.3`.
impl<const D: usize> Mul<f32> for FhrrAcc<D> {
    type Output = Self;
    fn mul(mut self, rhs: f32) -> Self::Output {
        self *= rhs;
        self
    }
}

/// Bundle a vector into the superposition:
/// [`add_weighted`](FhrrAcc::add_weighted) with weight 1.0.
impl<const D: usize> AddAssign<FhrrHV<D>> for FhrrAcc<D> {
    fn add_assign(&mut self, rhs: FhrrHV<D>) {
        self.add_weighted(&rhs, 1.0);
    }
}

impl<const D: usize> AddAssign<FhrrAcc<D>> for FhrrAcc<D> {
    fn add_assign(&mut self, rhs: FhrrAcc<D>) {
        self.zip_map_mut(rhs, |a, b| *a += b)
    }
}

/// Un-bundle: exactly remove a previously added vector from the superposition
/// (up to float rounding), restoring the accumulator as if it were never
/// added. This operation has no analog in normalized space — you can't un-vote
/// a majority.
impl<const D: usize> SubAssign<FhrrHV<D>> for FhrrAcc<D> {
    fn sub_assign(&mut self, rhs: FhrrHV<D>) {
        self.add_weighted(&rhs, -1.0);
    }
}
