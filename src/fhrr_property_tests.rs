use rand::prelude::*;
use std::array;
use std::f32::consts::{PI, TAU};

use super::*;

const D: usize = 1024;
type HV = FhrrHV<D>;
type Acc = FhrrAcc<D>;

// With D = 1024, the similarity of independent random vectors has a standard
// deviation of ~1/sqrt(2 * 1024) ~ 0.022, so 0.1 is a > 4-sigma orthogonality
// tolerance. Exact identities are checked at 0.9999 to leave room for the
// float rounding introduced by wrap()/sin_cos()/atan2().

// ==================== BIND / UNBIND ====================

#[test]
fn bind_with_identity_is_identity() {
    let a = HV::new();
    assert!(
        a.bind(&HV::identity()).similarity(&a) > 0.9999,
        "binding with identity should leave the vector unchanged"
    );
}

#[test]
fn bind_unbind_roundtrip() {
    // Unbind is the exact inverse of bind (conjugate multiplication).
    let a = HV::new();
    let b = HV::new();
    let sim = a.bind(&b).unbind(&b).similarity(&a);
    assert!(sim > 0.9999, "unbind should invert bind, got {}", sim);
}

#[test]
fn bind_is_commutative() {
    let a = HV::new();
    let b = HV::new();
    let sim = a.bind(&b).similarity(&b.bind(&a));
    assert!(sim > 0.9999, "bind should commute, got {}", sim);
}

#[test]
fn bind_produces_dissimilar_result() {
    let a = HV::new();
    let b = HV::new();
    let bound = a.bind(&b);
    assert!(
        bound.similarity(&a).abs() < 0.1,
        "bound result should be orthogonal to A, got {}",
        bound.similarity(&a)
    );
    assert!(
        bound.similarity(&b).abs() < 0.1,
        "bound result should be orthogonal to B, got {}",
        bound.similarity(&b)
    );
}

#[test]
fn phases_stay_wrapped_under_repeated_binding() {
    let mut x = HV::new();
    for _ in 0..100 {
        x = x.bind(&HV::new());
    }
    assert!(
        x.iter().all(|p| (-PI..=PI).contains(p)),
        "every phase should stay in [-PI, PI] after 100 binds"
    );
}

#[test]
fn bind_preserves_similarity_structure() {
    // Binding both sides by B adds the same phase to each element, leaving
    // every phase *difference* — and therefore the similarity — unchanged.
    // Exact algebra in FHRR, not the statistical property it is in binary.
    let a = HV::new();
    let b = HV::new();
    // A' = A perturbed by a small-phase vector (each phase moved by ~±0.1π),
    // giving sim(A, A') ~ 0.98.
    let a_prime = a.bind(&HV::new().pow(0.1));

    let before = a.similarity(&a_prime);
    let after = a.bind(&b).similarity(&a_prime.bind(&b));
    assert!(
        (before - after).abs() < 1e-4,
        "bind should preserve similarity exactly: before={}, after={}",
        before,
        after
    );
}

// ==================== SIMILARITY ====================

#[test]
fn identical_vectors_have_max_similarity() {
    let a = HV::new();
    assert_eq!(a.similarity(&a), 1.0);
}

#[test]
fn similarity_is_symmetric() {
    let a = HV::new();
    let b = HV::new();
    assert!(
        (a.similarity(&b) - b.similarity(&a)).abs() < 1e-12,
        "similarity should be symmetric"
    );
}

#[test]
fn multi_produces_randoms() {
    let vs = HV::multi(3);
    assert!(vs[0].similarity(&vs[1]).abs() < 0.1);
    assert!(vs[0].similarity(&vs[2]).abs() < 0.1);
}

#[test]
fn opposite_vectors_have_min_similarity() {
    // Adding PI to every phase negates every phasor.
    let a = HV::new();
    let opposite = a.bind(&FhrrHV::<D>([PI; D]));
    let sim = a.similarity(&opposite);
    assert!(
        (sim + 1.0).abs() < 1e-3,
        "opposite phasors should have similarity -1.0, got {}",
        sim
    );
}

#[test]
fn random_vectors_are_orthogonal() {
    // FHRR orthogonal is 0.0, not the 0.5 of the binary convention.
    let mut total = 0.0;
    let trials = 20;
    for _ in 0..trials {
        let a = HV::new();
        let b = HV::new();
        total += a.similarity(&b).abs();
    }
    let avg = total / trials as f64;
    assert!(
        avg < 0.05,
        "random vectors should average near-zero similarity, got {}",
        avg
    );
}

// ==================== BUNDLE ====================

#[test]
fn bundle_empty_is_identity() {
    let e = HV::bundle(&[]);
    assert_eq!(e.similarity(&HV::identity()), 1.0);
}

#[test]
fn finish_of_empty_accumulator_is_identity() {
    // A fully cancelled (all-zero) element resolves via atan2(0, 0) == 0 to
    // the identity phase — the FHRR analog of the binary ties-toward-1 rule.
    let hv = Acc::default().finish();
    assert_eq!(hv.similarity(&HV::identity()), 1.0);
}

#[test]
fn bundle_result_similar_to_inputs() {
    let vs = HV::multi(3);
    let bund = HV::bundle(&vs);
    for (i, v) in vs.iter().enumerate() {
        let sim = bund.similarity(v);
        assert!(
            sim > 0.3,
            "bundle should stay similar to member {}, got {}",
            i,
            sim
        );
    }
}

#[test]
fn bundle_is_dissimilar_to_non_members() {
    let vs = HV::multi(3);
    let bund = HV::bundle(&vs);
    let outsider = HV::new();
    assert!(
        bund.similarity(&outsider).abs() < 0.1,
        "bundle should be orthogonal to non-members, got {}",
        bund.similarity(&outsider)
    );
}

#[test]
fn bundle_weighted_by_frequency() {
    let a = HV::new();
    let b = HV::new();
    let bund = HV::bundle(&[a, a, a, a, a, b]);
    let sim_a = bund.similarity(&a);
    let sim_b = bund.similarity(&b);
    assert!(
        sim_a > 0.9,
        "result should be very similar to A (5 copies), got {}",
        sim_a
    );
    assert!(
        sim_a > sim_b,
        "similarity to A should exceed similarity to B"
    );
}

#[test]
fn to_from_bytes_roundtrip() {
    let hvs = HV::multi(4);
    for hv in &hvs {
        assert_eq!(HV::from_bytes(&hv.to_bytes()), *hv);
    }
}

#[test]
fn from_bytes_rejects_wrong_length() {
    assert!(std::panic::catch_unwind(|| HV::from_bytes(&[0u8; 7])).is_err());
}

// ==================== ACCUMULATOR ALGEBRA ====================

#[test]
fn unbundle_exactly_removes_a_member() {
    // Subtracting a previously added vector restores the accumulator as if it
    // were never bundled (up to float rounding).
    let a = HV::new();
    let b = HV::new();
    let c = HV::new();

    let mut acc = Acc::default();
    acc += a;
    acc += b;
    acc += c;
    acc -= c;

    let mut two = Acc::default();
    two += a;
    two += b;

    assert!(
        acc.similarity(&two) > 0.9999,
        "un-bundling C from {{A,B,C}} should leave exactly {{A,B}}"
    );
    assert!(acc.finish().similarity(&two.finish()) > 0.999);
}

#[test]
fn accumulator_self_similarity_is_one() {
    let mut acc = Acc::default();
    for v in HV::multi(3) {
        acc += v;
    }
    let sim = acc.similarity(&acc);
    assert!(
        (sim - 1.0).abs() < 1e-4,
        "cosine self-similarity should be 1.0, got {}",
        sim
    );
}

#[test]
fn single_vector_survives_accumulator_roundtrip() {
    // From<FhrrHV> lifts into the accumulator; finish() normalizes back.
    // With one vector there is nothing to lose, so the phases come back
    // intact (atan2(sin t, cos t) == t up to float rounding).
    let a = HV::new();
    let roundtrip = Acc::from(a).finish();
    assert!(
        roundtrip.similarity(&a) > 0.9999,
        "single vector should survive the accumulator roundtrip"
    );
}

#[test]
fn accumulator_add_merges_superpositions() {
    // acc{A,B} + acc{C} accumulates the identical sums as acc{A,B,C} — the
    // float additions happen in the same order, so this is bitwise equal.
    let a = HV::new();
    let b = HV::new();
    let c = HV::new();

    let mut ab = Acc::default();
    ab += a;
    ab += b;

    let merged = ab + Acc::from(c);

    let mut direct = Acc::default();
    direct += a;
    direct += b;
    direct += c;

    assert_eq!(merged, direct, "acc + acc should merge the superpositions");
}

#[test]
fn accumulator_sub_removes_a_superposition() {
    // acc{A,B,C} - acc{C} leaves acc{A,B} (up to float rounding).
    let a = HV::new();
    let b = HV::new();
    let c = HV::new();

    let mut abc = Acc::default();
    abc += a;
    abc += b;
    abc += c;

    let removed = abc - Acc::from(c);

    let mut ab = Acc::default();
    ab += a;
    ab += b;

    assert!(
        removed.similarity(&ab) > 0.9999,
        "acc - acc should un-merge the superpositions"
    );
}

#[test]
fn accumulator_bind_distributes_exactly() {
    // (A + B) bound by C equals A-bound-by-C + B-bound-by-C: distributivity
    // is exact algebra in complex land, not a statistical property.
    let a = HV::new();
    let b = HV::new();
    let c = HV::new();

    let mut acc = Acc::default();
    acc += a;
    acc += b;
    let bound_after = acc.bind(&c);

    let mut bound_before = Acc::default();
    bound_before += a.bind(&c);
    bound_before += b.bind(&c);

    assert!(
        bound_after.similarity(&bound_before) > 0.9999,
        "bind should distribute exactly over the superposition"
    );
}

#[test]
fn accumulator_bind_acc_is_pairwise_bind_bundle() {
    // Binding two accumulators equals bundling every pairwise bind of their
    // members: acc{a0,a1}.bind_acc(acc{b0,b1}) == {a0*b0, a0*b1, a1*b0, a1*b1}.
    // Elementwise complex product = sum over the N*M pairwise phase additions.
    let a = [HV::new(), HV::new()];
    let b = [HV::new(), HV::new()];

    let mut acc_a = Acc::default();
    acc_a += a[0];
    acc_a += a[1];
    let mut acc_b = Acc::default();
    acc_b += b[0];
    acc_b += b[1];
    let bound = acc_a.bind_acc(&acc_b);

    let mut expected = Acc::default();
    for x in &a {
        for y in &b {
            expected += x.bind(y);
        }
    }

    assert!(
        bound.similarity(&expected) > 0.9999,
        "bind_acc should equal the bundle of all pairwise bindings"
    );
}

#[test]
fn accumulator_bind_acc_generalizes_bind() {
    // Binding by a hypervector equals binding by that hypervector lifted into
    // a single-member accumulator: acc.bind(&c) == acc.bind_acc(&c.into()).
    // This is what makes bind_acc a true generalization of bind.
    let a = HV::new();
    let b = HV::new();
    let c = HV::new();

    let mut acc = Acc::default();
    acc += a;
    acc += b;

    let via_bind = acc.bind(&c);
    let via_acc = acc.bind_acc(&Acc::from(c));
    assert!(
        via_bind.similarity(&via_acc) > 0.9999,
        "binding by a vector should equal binding by its lifted accumulator"
    );
}

// ==================== FFT ====================

/// Largest per-element error between two accumulators' complex components.
fn max_abs_err<const N: usize>(a: &FhrrAcc<N>, b: &FhrrAcc<N>) -> f32 {
    a.re.iter()
        .zip(b.re.iter())
        .chain(a.im.iter().zip(b.im.iter()))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// A random complex accumulator: unit phasors at random phases, each scaled by
/// a random magnitude, so both `re` and `im` carry nontrivial values (unlike a
/// bundle of unit vectors, which this generalizes).
fn random_acc<const N: usize>() -> FhrrAcc<N> {
    let mut rng = rand::rng();
    FhrrAcc {
        re: Box::new(array::from_fn(|_| rng.random_range(-2.0..2.0))),
        im: Box::new(array::from_fn(|_| rng.random_range(-2.0..2.0))),
    }
}

#[test]
fn backward_fft_inverts_forward_fft() {
    // The pair round-trips to the identity in both orders (unitary convention:
    // both directions scaled by 1/sqrt(D)).
    let acc = random_acc::<D>();

    let fwd_then_back = acc.forward_fft().backward_fft();
    let back_then_fwd = acc.backward_fft().forward_fft();

    let e1 = max_abs_err(&acc, &fwd_then_back);
    let e2 = max_abs_err(&acc, &back_then_fwd);
    // D = 1024 f32 butterflies accumulate a little rounding; 1e-3 is generous
    // headroom over the observed ~1e-4.
    assert!(e1 < 1e-3, "forward then backward should be identity, max err {e1}");
    assert!(e2 < 1e-3, "backward then forward should be identity, max err {e2}");
}

#[test]
fn fft_preserves_norm() {
    // The whole point of the unitary convention: each transform is an isometry,
    // so the L2 norm (and hence similarity) is invariant across the domain
    // boundary. Holds for both directions independently.
    let acc = random_acc::<D>();
    let n = acc.norm();

    let fwd = acc.forward_fft().norm();
    let back = acc.backward_fft().norm();

    assert!(
        (fwd - n).abs() / n < 1e-4,
        "forward_fft should preserve norm: {n} -> {fwd}"
    );
    assert!(
        (back - n).abs() / n < 1e-4,
        "backward_fft should preserve norm: {n} -> {back}"
    );
}

#[test]
fn forward_fft_matches_naive_dft() {
    // Gold-standard check against the mathematical definition at a small size,
    // with the unitary 1/sqrt(M) scaling:
    // X[k] = (1/sqrt(M)) * sum_n x[n] * exp(-2*PI*i * k*n / M).
    const M: usize = 8;
    let acc = random_acc::<M>();
    let got = acc.forward_fft();
    let scale = 1.0 / (M as f32).sqrt();

    for k in 0..M {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for n in 0..M {
            let theta = -TAU * (k * n) as f32 / M as f32;
            let (s, c) = theta.sin_cos();
            // (acc.re[n] + i*acc.im[n]) * (c + i*s)
            re += acc.re[n] * c - acc.im[n] * s;
            im += acc.re[n] * s + acc.im[n] * c;
        }
        let (re, im) = (re * scale, im * scale);
        assert!(
            (got.re[k] - re).abs() < 1e-4 && (got.im[k] - im).abs() < 1e-4,
            "bin {k}: got ({}, {}), naive ({re}, {im})",
            got.re[k],
            got.im[k]
        );
    }
}

#[test]
fn fft_turns_circular_convolution_into_elementwise_product() {
    // The convolution theorem, which is *why* FHRR works: circular convolution
    // in the spatial domain equals elementwise complex multiplication in the
    // frequency domain. Since bind_acc IS that elementwise product, this ties
    // the FFT directly to binding. Under the unitary 1/sqrt(M) scaling the
    // identity carries a sqrt(M) factor:
    //   forward_fft(circconv(a, b)) == sqrt(M) * forward_fft(a).bind_acc(forward_fft(b)).
    const M: usize = 16;
    let a = random_acc::<M>();
    let b = random_acc::<M>();

    // Spatial circular convolution: c[n] = sum_k a[k] * b[(n - k) mod M].
    let mut c = FhrrAcc::<M>::default();
    for n in 0..M {
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for k in 0..M {
            let j = (n + M - k % M) % M;
            re += a.re[k] * b.re[j] - a.im[k] * b.im[j];
            im += a.re[k] * b.im[j] + a.im[k] * b.re[j];
        }
        c.re[n] = re;
        c.im[n] = im;
    }

    let lhs = c.forward_fft();
    let rhs = a.forward_fft().bind_acc(&b.forward_fft()) * (M as f32).sqrt();
    let err = max_abs_err(&lhs, &rhs);
    assert!(
        err < 1e-3,
        "FFT of a circular convolution should equal the product of the FFTs, max err {err}"
    );
}

// ==================== ADJOINTS ====================

/// Assert that `f_back` is the adjoint of `f` under [`FhrrAcc::inner`]:
/// `<f(x), d> == <x, f_back(d)>` for random `x`, `d`. This is the dot-product
/// test for a *linear* operator — it pins the backward pass as the exact
/// transpose of the forward, catching an inverse-instead-of-adjoint swap, a
/// dropped conjugate, or an FFT normalization mismatch. `inner` is the real
/// inner product on R^(2D), so a per-element rotation's adjoint is its inverse
/// rotation and a unitary map's adjoint is its inverse.
fn assert_adjoint(f: impl Fn(&Acc) -> Acc, f_back: impl Fn(&Acc) -> Acc) {
    let x = random_acc::<D>();
    let d = random_acc::<D>();
    let lhs = f(&x).inner(&d);
    let rhs = x.inner(&f_back(&d));
    assert!(
        (lhs - rhs).abs() < 1e-3 * lhs.abs().max(1.0),
        "lhs={lhs} rhs={rhs}"
    );
}

#[test]
fn backward_is_adjoint_of_forward() {
    // bind's adjoint is unbind: each element is rotated by +theta, whose
    // transpose is rotation by -theta (the conjugate). A bind/bind pairing or a
    // dropped conjugate in unbind would break this.
    let w = HV::new();
    assert_adjoint(|x| x.bind(&w), |d| d.unbind(&w));

    // The unitary FFT is orthogonal on R^(2D), so forward and backward are
    // mutual adjoints (as well as mutual inverses). A non-unitary
    // normalization — e.g. raw forward with 1/D backward — would fail here.
    assert_adjoint(|x| x.forward_fft(), |d| d.backward_fft());

    // leaky_relu is nonlinear, so its adjoint is the VJP *at the forward
    // input*: <leaky_relu(x), d> == <x, leaky_relu_backward(d, x)>. The mask
    // must come from the same x the forward saw, so x is generated once and
    // shared — it can't ride the single-argument assert_adjoint, whose backward
    // sees only d. Sourcing the mask from d instead of x, or using a slope in
    // the backward that disagrees with the forward, would fail this.
    let x = random_acc::<D>();
    let d = random_acc::<D>();
    let lhs = x.leaky_relu().inner(&d);
    let rhs = x.inner(&d.leaky_relu_backward(&x));
    assert!(
        (lhs - rhs).abs() < 1e-3 * lhs.abs().max(1.0),
        "leaky_relu adjoint: lhs={lhs} rhs={rhs}"
    );
}

#[test]
fn accumulator_unbind_inverts_bind() {
    let vs = HV::multi(3);
    let c = HV::new();
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }
    let roundtrip = acc.bind(&c).unbind(&c);
    assert!(
        acc.similarity(&roundtrip) > 0.9999,
        "unbind should exactly invert bind on the accumulator"
    );
}

#[test]
fn conjugate_flips_phases_and_keeps_magnitudes() {
    // Negating the imaginary part mirrors every element across the real axis:
    // the phase changes sign exactly, the magnitude is untouched, and the
    // real part is bitwise unchanged.
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }

    let out = acc.conjugate();
    for i in 0..D {
        assert_eq!(out.re[i], acc.re[i], "real part of element {i} should be untouched");
        assert_eq!(out.im[i], -acc.im[i], "imaginary part of element {i} should flip");
        assert!(
            (out.im[i].atan2(out.re[i]) - -acc.im[i].atan2(acc.re[i])).abs() < 1e-6,
            "phase of element {i} should flip sign"
        );
    }
    assert_eq!(out.norm(), acc.norm(), "conjugation should preserve magnitudes");
}

#[test]
fn conjugate_is_self_inverse() {
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }

    // Double negation is exact: `-(-x) == x` bitwise for f32.
    assert_eq!(acc.conjugate().conjugate(), acc);
}

#[test]
fn conjugate_distributes_and_swaps_bind_direction() {
    // conj(acc.bind(u)) == conj(acc).unbind(u): the same float operations in
    // the same order, so bitwise equality, not a tolerance.
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }
    let u = HV::new();

    let lhs = acc.bind(&u).conjugate();
    let rhs = acc.conjugate().unbind(&u);
    assert_eq!(lhs, rhs);
}

#[test]
fn role_filler_query_on_accumulator() {
    // Bundle three role-filler bindings in the accumulator, then unbind a
    // role directly on the muddy vector: the matching filler should win.
    let roles = HV::multi(3);
    let fillers = HV::multi(3);

    let mut acc = Acc::default();
    for (role, filler) in roles.iter().zip(&fillers) {
        acc += role.bind(filler);
    }

    let query = acc.unbind(&roles[0]).finish();
    let sim_match = query.similarity(&fillers[0]);
    let sim_other1 = query.similarity(&fillers[1]);
    let sim_other2 = query.similarity(&fillers[2]);

    assert!(
        sim_match > 0.3,
        "query should recover the bound filler, got {}",
        sim_match
    );
    assert!(sim_match > sim_other1 && sim_match > sim_other2);
}

#[test]
fn positive_scaling_is_invisible_to_queries() {
    // Cosine similarity is scale-invariant and finish() reads only phases,
    // so a positive uniform scale changes no query result.
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }

    let scaled = acc.clone() * 3.7;
    for v in &vs {
        assert!(
            (acc.similarity_to(v) - scaled.similarity_to(v)).abs() < 1e-4,
            "scaling should not change similarity queries"
        );
    }
    assert!(scaled.finish().similarity(&acc.finish()) > 0.9999);
}

#[test]
fn scaling_decays_old_contents() {
    // acc *= s before adding makes the new vector outvote the old one.
    let old = HV::new();
    let recent = HV::new();

    let mut acc = Acc::from(old);
    acc *= 0.25;
    acc += recent;

    let sim_recent = acc.similarity_to(&recent);
    let sim_old = acc.similarity_to(&old);
    assert!(
        sim_recent > 0.8,
        "full-weight vector should dominate, got {}",
        sim_recent
    );
    assert!(
        sim_recent > sim_old,
        "decayed vector should be outvoted: recent {} vs old {}",
        sim_recent,
        sim_old
    );
}

#[test]
fn scaled_merge_matches_weighted_adds() {
    // a*0.7 + b*0.3 on whole accumulators is the same superposition as
    // weighting the vectors on the way in; identical float order, so bitwise.
    let a = HV::new();
    let b = HV::new();

    let merged = Acc::from(a) * 0.7 + Acc::from(b) * 0.3;

    let mut weighted = Acc::default();
    weighted.add_weighted(&a, 0.7);
    weighted.add_weighted(&b, 0.3);

    assert_eq!(merged, weighted);
}

#[test]
fn negative_scaling_flips_the_superposition() {
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }

    let flipped = acc.clone() * -1.0;
    let sim = flipped.finish().similarity(&acc.finish());
    assert!(
        (sim + 1.0).abs() < 1e-3,
        "negating should flip every phasor, got {}",
        sim
    );
}

#[test]
fn weighted_add_matches_repeated_add() {
    // A weight of 5.0 is exactly five votes: same superposition as adding
    // the vector five times.
    let a = HV::new();
    let b = HV::new();

    let mut weighted = Acc::default();
    weighted.add_weighted(&a, 5.0);
    weighted.add_weighted(&b, 1.0);

    let mut repeated = Acc::default();
    for _ in 0..5 {
        repeated += a;
    }
    repeated += b;

    assert!(
        weighted.similarity(&repeated) > 0.9999,
        "weight 5.0 should equal five unweighted adds"
    );
    assert!(
        weighted.finish().similarity(&a) > 0.9,
        "the heavily weighted vector should dominate the bundle"
    );
}

#[test]
fn similarity_weighted_rebundling() {
    // The soft-cleanup loop: score a codebook against the accumulator, then
    // re-bundle the codebook weighted by those scores. Members (high score)
    // survive at full strength; non-members (score ~0) barely enter.
    let code = HV::multi(4);
    let mut acc = Acc::default();
    acc += code[0];
    acc += code[1]; // members: 0 and 1; outsiders: 2 and 3

    // Snapshot all scores before mutating anything.
    let weights: Vec<f32> = code
        .iter()
        .map(|v| acc.similarity_to(v).max(0.0))
        .collect();

    let mut refined = Acc::default();
    for (v, w) in code.iter().zip(&weights) {
        refined.add_weighted(v, *w);
    }

    assert!(
        refined.similarity_to(&code[0]) > 0.3,
        "member should survive re-bundling, got {}",
        refined.similarity_to(&code[0])
    );
    assert!(
        refined.similarity_to(&code[1]) > 0.3,
        "member should survive re-bundling, got {}",
        refined.similarity_to(&code[1])
    );
    assert!(
        refined.similarity_to(&code[3]).abs() < 0.15,
        "outsider should stay near orthogonal, got {}",
        refined.similarity_to(&code[3])
    );
}

#[test]
fn similarity_to_matches_lifted_similarity() {
    // Comparing acc-to-unit directly must agree with lifting the unit vector
    // into an accumulator and comparing acc-to-acc.
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }
    let probe = vs[0];

    let direct = acc.similarity_to(&probe);
    let lifted = acc.similarity(&Acc::from(probe));
    assert!(
        (direct - lifted).abs() < 1e-4,
        "direct ({}) and lifted ({}) similarity should agree",
        direct,
        lifted
    );

    let single = Acc::from(probe).similarity_to(&probe);
    assert!(
        (single - 1.0).abs() < 1e-4,
        "a lifted vector should have similarity 1.0 to itself, got {}",
        single
    );
}

#[test]
fn role_filler_query_without_normalizing() {
    // The retrieval loop similarity_to exists for: unbind a role on the muddy
    // accumulator and score codebook entries directly — no finish() needed.
    let roles = HV::multi(3);
    let fillers = HV::multi(3);

    let mut acc = Acc::default();
    for (role, filler) in roles.iter().zip(&fillers) {
        acc += role.bind(filler);
    }

    let query = acc.unbind(&roles[1]);
    let sims: Vec<f32> = fillers.iter().map(|f| query.similarity_to(f)).collect();

    assert!(
        sims[1] > 0.3,
        "query should recover the bound filler, got {}",
        sims[1]
    );
    assert!(sims[1] > sims[0] && sims[1] > sims[2]);
}

// ==================== LEAKY RELU ====================

#[test]
fn leaky_relu_squashes_only_negative_real_elements() {
    // Element-level: a negative-real element is scaled in BOTH components by
    // the leaky slope (phase preserved); a non-negative-real element passes
    // through untouched.
    let mut acc = Acc::default();
    acc.re[0] = -1.0;
    acc.im[0] = 1.0;
    acc.re[1] = 1.0;
    acc.im[1] = -1.0;
    acc.re[2] = -0.5;
    acc.im[2] = -0.5;

    let out = acc.leaky_relu();
    assert!((out.re[0] - -0.25).abs() < 1e-6, "re should be scaled by 0.25");
    assert!((out.im[0] - 0.25).abs() < 1e-6, "im should be scaled by 0.25");
    assert_eq!(out.re[1], 1.0, "non-negative-real element should be untouched");
    assert_eq!(out.im[1], -1.0, "non-negative-real element should be untouched");
    assert!(
        (out.im[2].atan2(out.re[2]) - acc.im[2].atan2(acc.re[2])).abs() < 1e-6,
        "phase should survive the magnitude squash"
    );
}

#[test]
fn leaky_relu_preserves_phases_of_a_superposition() {
    // For every element of a real superposition, leaky ReLU keeps the phase
    // exactly (scaling both components fixes atan2) and leaves
    // non-negative-real elements untouched.
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }

    let out = acc.leaky_relu();
    for i in 0..D {
        assert!(
            (out.im[i].atan2(out.re[i]) - acc.im[i].atan2(acc.re[i])).abs() < 1e-6,
            "phase of element {} should survive leaky ReLU",
            i
        );
        if acc.re[i] >= 0.0 {
            assert_eq!(out.re[i], acc.re[i], "positive-real element {} changed", i);
            assert_eq!(out.im[i], acc.im[i], "positive-real element {} changed", i);
        } else {
            assert!(
                (out.re[i] - 0.25 * acc.re[i]).abs() < 1e-6,
                "negative-real element {} should be squashed",
                i
            );
            assert!(
                (out.im[i] - 0.25 * acc.im[i]).abs() < 1e-6,
                "negative-real element {} should be squashed",
                i
            );
        }
    }
}

#[test]
fn leaky_relu_is_invertible() {
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }

    let roundtrip = acc.leaky_relu().inverse_leaky_relu();
    assert!(
        acc.similarity(&roundtrip) > 0.9999,
        "inverse leaky ReLU should restore the accumulator, got {}",
        acc.similarity(&roundtrip)
    );
}

#[test]
fn leaky_relu_backward_scales_only_squashed_gradients() {
    // The training pair: leaky_relu(0.25) forward, backward pass multiplies
    // the gradient by the same 0.25 slope where the forward input was
    // negative, and passes it through untouched elsewhere.
    let mut acc = Acc::default();
    acc.re[0] = -1.0;
    acc.im[0] = 1.0;
    acc.re[1] = 1.0;
    acc.im[1] = -1.0;

    let mut grad = Acc::default();
    grad.re[0] = 4.0;
    grad.im[0] = -2.0;
    grad.re[1] = 3.0;
    grad.im[1] = 5.0;

    let back = grad.leaky_relu_backward(&acc);
    assert!((back.re[0] - 1.0).abs() < 1e-6, "squashed re gradient should be 0.25x");
    assert!((back.im[0] - -0.5).abs() < 1e-6, "squashed im gradient should be 0.25x");
    assert_eq!(back.re[1], 3.0, "untouched re gradient should pass through");
    assert_eq!(back.im[1], 5.0, "untouched im gradient should pass through");
}

// ==================== FRACTIONAL POWER (pow) ====================

#[test]
fn pow_zero_is_identity_and_two_is_self_bind() {
    let x = HV::new();
    assert_eq!(x.pow(0.0).similarity(&HV::identity()), 1.0);
    assert!(
        x.pow(2.0).similarity(&x.bind(&x)) > 0.9999,
        "x^2 should equal x bound with itself"
    );
}

#[test]
fn pow_gives_smooth_similarity_kernel() {
    // For uniform random phases, sim(x^t1, x^t2) ~ sinc(|t1 - t2| * PI):
    // delta 0.5 -> sin(PI/2)/(PI/2) ~ 0.637, delta 1.0 -> sin(PI)/PI = 0.
    let x = HV::new();

    let at_half = x.pow(1.0).similarity(&x.pow(1.5));
    assert!(
        (at_half - std::f64::consts::FRAC_2_PI).abs() < 0.05,
        "kernel at delta 0.5 should be ~0.637, got {}",
        at_half
    );

    // Noise floor: std of the mean is 1/sqrt(2 * 1024) ~ 0.022, so 0.1 is a
    // ~4.5-sigma bound.
    let at_one = x.similarity(&x.pow(2.0));
    assert!(
        at_one.abs() < 0.1,
        "kernel at delta 1.0 should be ~0, got {}",
        at_one
    );

    // Similarity decays monotonically with |t1 - t2| inside the main lobe.
    let near = x.similarity(&x.pow(1.25));
    let far = x.similarity(&x.pow(1.75));
    assert!(
        near > far,
        "kernel should decay with distance: {} vs {}",
        near,
        far
    );
}

// ==================== PERMUTE ====================

#[test]
fn permute_is_invertible() {
    let a = HV::new();
    assert!(a.permute(37).permute(-37).similarity(&a) > 0.9999);
}

#[test]
fn permute_creates_dissimilar_vector() {
    let a = HV::new();
    assert!(
        a.permute(1).similarity(&a).abs() < 0.1,
        "permuted vector should be orthogonal to the original"
    );
}

#[test]
fn permute_distributes_over_bind() {
    let a = HV::new();
    let b = HV::new();
    let bound_first = a.bind(&b).permute(5);
    let permuted_first = a.permute(5).bind(&b.permute(5));
    assert!(
        bound_first.similarity(&permuted_first) > 0.9999,
        "permute should distribute exactly over bind"
    );
}

#[test]
fn accumulator_permute_matches_member_permute() {
    // Permuting the superposition equals superposing the permuted members.
    let vs = HV::multi(3);
    let mut acc = Acc::default();
    for v in &vs {
        acc += *v;
    }
    let permuted_acc = acc.permute(7);

    let mut member_permuted = Acc::default();
    for v in &vs {
        member_permuted += v.permute(7);
    }

    assert!(permuted_acc.similarity(&member_permuted) > 0.9999);
}

// ==================== RANGE (LEVEL ENCODING) ====================

#[test]
fn range_returns_requested_count() {
    // range(n) yields exactly n hypervectors.
    assert_eq!(HV::range(11).len(), 11);
    assert_eq!(HV::range(1).len(), 1);
}

#[test]
fn range_endpoints_are_orthogonal() {
    // The top level is base.pow(1.0): in expectation it is orthogonal to
    // level 0, the FHRR analog of the binary complement. Noise floor is
    // ~0.022, so 0.1 is a > 4-sigma bound (see header comment).
    let levels = HV::range(11);
    let sim = levels[0].similarity(&levels[10]);
    assert!(
        sim.abs() < 0.1,
        "first and last level should be ~orthogonal, got {}",
        sim
    );
}

#[test]
fn range_similarity_decreases_monotonically() {
    // Similarity to level 0 must fall as the index grows. Early gaps are
    // small but near-deterministic (phases barely rotated), late gaps are
    // ~0.1 and dominate the ~0.022 noise, so strict monotonicity holds.
    let levels = HV::range(11);
    for i in 0..levels.len() - 1 {
        let near = levels[0].similarity(&levels[i]);
        let far = levels[0].similarity(&levels[i + 1]);
        assert!(
            near > far,
            "level {} (sim {}) should be more similar to 0 than level {} (sim {})",
            i,
            near,
            i + 1,
            far
        );
    }
}

#[test]
fn range_adjacent_levels_are_similar() {
    // Each step is a fractional bind by base^(1/10), so neighbors agree at
    // ~sinc(PI/10) ~ 0.984.
    let levels = HV::range(11);
    for i in 0..levels.len() - 1 {
        let sim = levels[i].similarity(&levels[i + 1]);
        assert!(
            sim > 0.95,
            "adjacent levels {} and {} should be very similar, got {}",
            i,
            i + 1,
            sim
        );
    }
}

#[test]
fn range_builds_from_fractional_binding() {
    // out[i + 1] == out[i] bound with the level-1 vector: range is built
    // from repeated fractional binding, not arbitrary per-level vectors.
    let levels = HV::range(11);
    let step = levels[1];
    for i in 0..levels.len() - 1 {
        let bound = levels[i].bind(&step);
        assert!(
            bound.similarity(&levels[i + 1]) > 0.9999,
            "level {} bound with level 1 should equal level {}",
            i,
            i + 1
        );
    }
}

#[test]
fn range_endpoints_orthogonal_for_small_ranges() {
    // n = 2 (single step to base.pow(1.0)) and n = 4 must still land on
    // orthogonal endpoints, like binary handles indivisible step counts.
    for n in [2, 4] {
        let levels = HV::range(n);
        assert_eq!(levels.len(), n);
        let sim = levels[0].similarity(levels.last().unwrap());
        assert!(
            sim.abs() < 0.1,
            "range({}) endpoints should be ~orthogonal, got {}",
            n,
            sim
        );
    }
}

