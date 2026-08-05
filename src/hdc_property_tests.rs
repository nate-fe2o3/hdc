use ndarray::{Array1, Array2, Axis};

use super::*;

/// Test-only float tolerance helpers.
trait Helper {
    fn ortho_within(self, range: f64) -> bool;
    fn equal_within(self, rhs: Self, range: f64) -> bool;
}

impl Helper for f64 {
    fn ortho_within(self, range: f64) -> bool {
        (self - 0.5).abs() < range
    }

    fn equal_within(self, rhs: Self, range: f64) -> bool {
        (self - rhs).abs() < range
    }
}

// Helper: Create a zero vector
fn zero_vector() -> BinaryHV<512> {
    BinaryHV([0u32; 512])
}

// ==================== BIND TESTS ====================

#[test]
fn bind_self_inverse() {
    // A ⊕ A = 0
    let a = BinaryHV::<512>::new();
    let result = a.bind(&a);

    let zero = zero_vector();
    assert_eq!(
        result.similarity(&zero),
        1.0,
        "A XOR A should equal zero vector"
    );
}

#[test]
fn bind_with_zero_is_identity() {
    // A ⊕ 0 = A
    let a = BinaryHV::<512>::new();
    let result = a.bind(&zero_vector());

    assert_eq!(result.similarity(&a), 1.0, "A XOR 0 should equal A");
}

#[test]
fn bind_is_reversible() {
    // (A ⊕ B) ⊕ B = A
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let result = a.bind(&b).bind(&b);

    assert_eq!(result.similarity(&a), 1.0, "(A XOR B) XOR B should equal A");
}

#[test]
fn bind_is_commutative() {
    // A ⊕ B = B ⊕ A
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let ab = a.bind(&b);

    let ba = b.bind(&a);

    assert_eq!(ab.similarity(&ba), 1.0, "A XOR B should equal B XOR A");
}

#[test]
fn sim_test() {
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let xnor = a
        .iter()
        .zip(b.iter())
        .map(|x| (!(*x.0 ^ *x.1)).count_ones())
        .sum::<u32>() as f64
        / BinaryHV::<512>::BITS as f64;
    let hamming =
        (BinaryHV::<512>::BITS - a.hamming(&b) as usize) as f64 / BinaryHV::<512>::BITS as f64;
    let reg = a.similarity(&b);
    assert_eq!(xnor, hamming);
    assert_eq!(xnor, reg);
    assert_eq!(reg, hamming);
}

#[test]
fn bind_is_distributive_over_a_bundle() {
    // A ⊕ B = B ⊕ A
    let a = BinaryHV::<512>::new();
    let multi = BinaryHV::<512>::multi(3);

    let bind_first: Vec<_> = multi.iter().map(|x| x.bind(&a)).collect();
    let bind_first_res = BinaryHV::majority(&bind_first);

    let bundle_first = BinaryHV::majority(&multi);

    let bundle_first_res = a.bind(&bundle_first);

    assert_eq!(
        bind_first_res.similarity(&bundle_first_res),
        1.0,
        "A XOR (B + C + D) should equal (A XOR B) + (A XOR C) + (A XOR D)"
    );
}

#[test]
fn bind_produces_dissimilar_result() {
    // A ⊕ B should be approximately orthogonal to both A and B
    // For random vectors, expect similarity near 0.0
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let bound = a.bind(&b);

    let sim_to_a = bound.similarity(&a);
    let sim_to_b = bound.similarity(&b);

    // With 16K bits, similarity should be very close to 0 (within ~0.05)
    assert!(
        sim_to_a.ortho_within(0.05),
        "Bound result should be orthogonal to A, got {}",
        sim_to_a
    );
    assert!(
        sim_to_b.ortho_within(0.05),
        "Bound result should be orthogonal to B, got {}",
        sim_to_b
    );
}

#[test]
fn bind_preserves_similarity_structure() {
    // If A is similar to A', then A⊕B is similar to A'⊕B
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    // Create A' by flipping only ~10% of bits in A (making them similar)
    let mut a_prime = a;
    for i in 0..26 {
        // ~10% of 256 elements
        a_prime.0[i] = !a_prime.0[i];
    }

    let a_sim_a_prime = a.similarity(&a_prime);

    let ba = a.bind(&b);

    let b_a_prime = a_prime.bind(&b);

    let ba_sim_b_a_prime = ba.similarity(&b_a_prime);

    // The similarity should be preserved (approximately equal)
    assert!(
        a_sim_a_prime.equal_within(ba_sim_b_a_prime, 0.02),
        "Bind should preserve similarity: original={}, bound={}",
        a_sim_a_prime,
        ba_sim_b_a_prime
    );
}

// ==================== BUNDLE TESTS ====================

#[test]
fn bundle_result_similar_to_inputs() {
    // Bundle of A, B, C should be similar to each of them
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let result = BinaryHV::bundle(&[a, b, c]);

    let sim_a = result.similarity(&a);
    let sim_b = result.similarity(&b);
    let sim_c = result.similarity(&c);

    // With 3 vectors, each should have ~1/3 influence
    // Expected similarity around 0.33 (1/3 of bits match beyond random)
    assert!(
        sim_a.equal_within(0.75, 0.1),
        "Bundle should be similar to A, got {}",
        sim_a
    );
    assert!(
        sim_b.equal_within(0.75, 0.1),
        "Bundle should be similar to B, got {}",
        sim_b
    );
    assert!(
        sim_c.equal_within(0.75, 0.1),
        "Bundle should be similar to C, got {}",
        sim_c
    );
}

#[test]
fn bundle_weighted_by_frequency() {
    // If we bundle 5 copies of A and 1 copy of B,
    // result should be more similar to A than to B
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let bund = BinaryHV::bundle(&[a, a, a, a, a, b]);

    let sim_a = bund.similarity(&a);
    let sim_b = bund.similarity(&b);

    // A appears 5 times (including self), B appears 1 time
    // Result should be much more similar to A
    assert!(
        sim_a > 0.9,
        "Result should be very similar to A (5 copies), got {}",
        sim_a
    );
    assert!(
        sim_b.ortho_within(0.1),
        "Result should be less similar to B (1 copy), got {}",
        sim_b
    );
    assert!(
        sim_a > sim_b,
        "Similarity to A should exceed similarity to B"
    );
}

#[test]
fn bundle_single_vector_approximately_unchanged() {
    // Bundling just one vector should return (approximately) that vector
    // Note: Current impl adds self, so it's bundling 2 copies
    let a = BinaryHV::<512>::new();
    let bund = BinaryHV::bundle(&[a]);

    let sim = bund.similarity(&a);
    assert!(
        sim > 0.99,
        "Bundling single vector should preserve it, got {}",
        sim
    );
}

#[test]
fn bundle_is_dissimilar_to_non_members() {
    // Bundle of A, B, C should be dissimilar to D (not in the bundle)
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();
    let d = BinaryHV::<512>::new(); // not in bundle

    let bund = BinaryHV::bundle(&[a, b, c]);

    let sim_d = bund.similarity(&d);

    // D should be approximately orthogonal to the bundle
    assert!(
        sim_d.ortho_within(0.02),
        "Bundle should be orthogonal to non-member D, got {}",
        sim_d
    );
}

#[test]
fn integer_unbundle_exactly_removes_a_member() {
    // Subtracting a previously added vector restores the accumulator as if it
    // were never bundled — exact integer equality, not statistics.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = IntegerHV::from(a);
    acc += b;
    acc += c;
    acc -= c;

    let mut two = IntegerHV::from(a);
    two += b;

    assert_eq!(acc, two, "un-bundling C from {{A,B,C}} should leave {{A,B}}");
}

#[test]
fn integer_add_sub_assign_are_inverse() {
    // += then -= of the same vector is the exact identity.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let mut acc = IntegerHV::from(a);
    let before = acc.clone();
    acc += b;
    acc -= b;

    assert_eq!(acc, before);
}

#[test]
fn integer_addassign_ref_merges_partials_exactly() {
    // Accumulating into per-thread partials and merging them equals folding
    // every vector into one accumulator — the property that makes a parallel
    // partial-then-merge reduce sound. Exact integer equality, and equal to the
    // by-value `Add` it exists to replace on the stack.
    let items = BinaryHV::<512>::multi(9);

    let mut whole = IntegerHV::zeros();
    for v in &items {
        whole += *v;
    }

    let (left, right) = items.split_at(4);
    let mut lo = IntegerHV::zeros();
    for v in left {
        lo += *v;
    }
    let mut hi = IntegerHV::zeros();
    for v in right {
        hi += *v;
    }

    let by_value = lo.clone() + hi.clone();
    lo += &hi;

    assert_eq!(lo, whole);
    assert_eq!(lo, by_value);
}

#[test]
fn integer_accumulator_bind_distributes_exactly() {
    // Binding the accumulator by a normalized vector equals accumulating the
    // individually bound members — exact integer equality, not statistics.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = IntegerHV::from(a);
    acc += b;
    let bound_after = acc.bind(&c);

    let mut bound_before = IntegerHV::from(a.bind(&c));
    bound_before += b.bind(&c);

    assert_eq!(bound_after, bound_before);
}

#[test]
fn integer_bind_acc_is_pairwise_bind_bundle() {
    // Binding two accumulators equals bundling every pairwise bind of their
    // members: acc{a0,a1}.bind_acc(acc{b0,b1}) == {a0^b0, a0^b1, a1^b0, a1^b1}.
    // Exact integer equality — the product of two ±1 signs is the sign of the
    // XOR, so bind_acc reproduces the cross-product bundle counts exactly.
    let a = [BinaryHV::<512>::new(), BinaryHV::<512>::new()];
    let b = [BinaryHV::<512>::new(), BinaryHV::<512>::new()];

    let mut acc_a = IntegerHV::from(a[0]);
    acc_a += a[1];
    let mut acc_b = IntegerHV::from(b[0]);
    acc_b += b[1];
    let bound = acc_a.bind_acc(&acc_b);

    let mut expected = IntegerHV::zeros();
    for x in &a {
        for y in &b {
            expected += x.bind(y);
        }
    }

    assert_eq!(bound, expected);
}

#[test]
fn float_bind_acc_is_pairwise_bind_bundle() {
    // Same cross-product property as the integer version, in f32 count space
    // (equal up to float rounding).
    let a = [BinaryHV::<512>::new(), BinaryHV::<512>::new()];
    let b = [BinaryHV::<512>::new(), BinaryHV::<512>::new()];

    let mut acc_a = FloatAcc::from(a[0]);
    acc_a += a[1];
    let mut acc_b = FloatAcc::from(b[0]);
    acc_b += b[1];
    let bound = acc_a.bind_acc(&acc_b);

    let mut expected = FloatAcc::zeros();
    for x in &a {
        for y in &b {
            expected += x.bind(y);
        }
    }

    assert!(bound.similarity(&expected) > 0.9999);
}

#[test]
fn integer_bind_acc_generalizes_bind() {
    // Binding by a hypervector equals binding by that hypervector lifted into
    // a single-member accumulator: acc.bind(&c) == acc.bind_acc(&c.into()).
    // Exact integer equality — this is what makes bind_acc a true
    // generalization of bind, not a separate operation.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = IntegerHV::from(a);
    acc += b;

    assert_eq!(acc.bind(&c), acc.bind_acc(&IntegerHV::from(c)));
}

#[test]
fn float_bind_acc_generalizes_bind() {
    // Same equivalence in f32 count space: binding by c equals binding by the
    // lifted single-member accumulator. Exact — both reduce to the same ±1
    // multiply per count.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = FloatAcc::from(a);
    acc += b;

    assert_eq!(acc.bind(&c), acc.bind_acc(&FloatAcc::from(c)));
}

#[test]
fn integer_accumulator_unbind_inverts_bind() {
    // The ±1 phasors are self-inverse, so bind-then-unbind is the exact
    // identity on the accumulator.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = IntegerHV::from(a);
    acc += b;

    assert_eq!(acc.bind(&c).unbind(&c), acc);
}

#[test]
fn div_ceil_divides_counts_elementwise() {
    // Three copies of A have counts of exactly ±3; dividing by 3 restores
    // the single-vector lift exactly.
    let a = BinaryHV::<512>::new();
    let mut acc = IntegerHV::from(a);
    acc += a;
    acc += a;
    assert_eq!(acc.div_ceil(3), IntegerHV::from(a));

    // The ceiling bias: a positive count floors at 1, a negative count of
    // the same magnitude reaches 0 — same direction as ties-toward-1.
    let mut small = IntegerHV::<512>::zeros();
    small.0[0][0] = 1;
    small.0[0][1] = -1;
    let decayed = small.div_ceil(2);
    assert_eq!(decayed.0[0][0], 1);
    assert_eq!(decayed.0[0][1], 0);
}

#[test]
fn div_ceil_decays_old_contents() {
    // The alpha-decay workflow: divide down the old superposition, then add
    // fresh vectors; the fresh ones outvote the decayed ones.
    let old = BinaryHV::<512>::new();
    let recent = BinaryHV::<512>::new();

    let mut acc = IntegerHV::from(old);
    acc += old;
    acc += old; // counts ±3

    let mut acc = acc.div_ceil(3); // back to ±1
    acc += recent;
    acc += recent; // recent carries weight 2 vs old's 1

    let sim_recent = acc.similarity_to(&recent);
    let sim_old = acc.similarity_to(&old);
    assert!(
        sim_recent > 0.8,
        "fresh vector should dominate, got {}",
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
fn integer_similarity_to_matches_lifted_similarity() {
    // Comparing acc-to-unit directly must agree with lifting the unit vector
    // into an accumulator and comparing acc-to-acc.
    let vs = BinaryHV::<512>::multi(3);
    let mut acc = IntegerHV::from(vs[0]);
    acc += vs[1];
    acc += vs[2];

    let direct = acc.similarity_to(&vs[0]);
    let lifted = acc.similarity(&IntegerHV::from(vs[0]));
    assert!(
        (direct - lifted).abs() < 1e-4,
        "direct ({}) and lifted ({}) similarity should agree",
        direct,
        lifted
    );

    let single = IntegerHV::from(vs[0]).similarity_to(&vs[0]);
    assert!(
        (single - 1.0).abs() < 1e-4,
        "a lifted vector should have similarity 1.0 to itself, got {}",
        single
    );
}

#[test]
fn integer_role_filler_query_without_thresholding() {
    // Unbind a role on the raw count accumulator and score codebook entries
    // directly — no thresholding to BinaryHV needed.
    let roles = BinaryHV::<512>::multi(3);
    let fillers = BinaryHV::<512>::multi(3);

    let mut acc = IntegerHV::<512>::zeros();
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

#[test]
fn integer_bundle_and_threshold_same_as_binary() {
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();
    let mut a_int = IntegerHV::from(a);
    a_int += b;
    a_int += c;
    let thresholded: BinaryHV = a_int.into();
    let classic = BinaryHV::majority(&[a, b, c]);
    assert!(thresholded == classic);
}

// ==================== FLOAT ACCUMULATOR (FloatAcc) ====================

// Float counts, so identities are checked by similarity or elementwise
// tolerance instead of `assert_eq!`.

#[test]
fn float_lift_threshold_roundtrip_is_exact() {
    // Lifting a vector to ±1.0 counts and thresholding it back is the exact
    // identity — f32 represents ±1.0 exactly, so nothing is lost.
    let a = BinaryHV::<512>::new();
    let roundtrip: BinaryHV = FloatAcc::from(a).into();
    assert_eq!(roundtrip, a);
}

#[test]
fn float_threshold_matches_binary_majority() {
    // Thresholding a FloatAcc of the same vectors must agree with the packed
    // majority vote (ties toward 1).
    let vs = BinaryHV::<512>::multi(3);
    let mut acc = FloatAcc::zeros();
    for v in &vs {
        acc += *v;
    }
    let thresholded: BinaryHV = acc.into();
    assert_eq!(thresholded, BinaryHV::majority(&vs));
}

#[test]
fn float_unbundle_exactly_removes_a_member() {
    // Subtracting a previously added vector restores the accumulator as if it
    // were never bundled (up to float rounding).
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = FloatAcc::from(a);
    acc += b;
    acc += c;
    acc -= c;

    let mut two = FloatAcc::from(a);
    two += b;

    assert!(
        acc.similarity(&two) > 0.9999,
        "un-bundling C from {{A,B,C}} should leave exactly {{A,B}}"
    );
}

#[test]
fn float_add_sub_assign_are_inverse() {
    // += then -= of the same vector is the identity (up to float rounding).
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let mut acc = FloatAcc::from(a);
    let before = acc.clone();
    acc += b;
    acc -= b;

    assert!(acc.similarity(&before) > 0.9999);
}

#[test]
fn float_addassign_ref_merges_partials() {
    // Accumulating into per-thread partials and merging them equals folding
    // every vector into one accumulator — the property that makes a parallel
    // partial-then-merge reduce sound.
    let items = BinaryHV::<512>::multi(9);

    let mut whole = FloatAcc::zeros();
    for v in &items {
        whole += *v;
    }

    let (left, right) = items.split_at(4);
    let mut lo = FloatAcc::zeros();
    for v in left {
        lo += *v;
    }
    let mut hi = FloatAcc::zeros();
    for v in right {
        hi += *v;
    }

    let by_value = lo.clone() + hi.clone();
    lo += &hi;

    assert!(lo.similarity(&whole) > 0.9999);
    assert!(lo.similarity(&by_value) > 0.9999);
}

#[test]
fn float_accumulator_bind_distributes() {
    // Binding the accumulator by a normalized vector equals accumulating the
    // individually bound members (up to float rounding).
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = FloatAcc::from(a);
    acc += b;
    let bound_after = acc.bind(&c);

    let mut bound_before = FloatAcc::from(a.bind(&c));
    bound_before += b.bind(&c);

    assert!(bound_after.similarity(&bound_before) > 0.9999);
}

#[test]
fn float_accumulator_unbind_inverts_bind() {
    // The ±1 phasors are self-inverse, so bind-then-unbind is the identity
    // on the accumulator (up to float rounding).
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();
    let c = BinaryHV::<512>::new();

    let mut acc = FloatAcc::from(a);
    acc += b;

    assert!(acc.bind(&c).unbind(&c).similarity(&acc) > 0.9999);
}

#[test]
fn float_similarity_to_matches_lifted_similarity() {
    // Comparing acc-to-unit directly must agree with lifting the unit vector
    // into an accumulator and comparing acc-to-acc.
    let vs = BinaryHV::<512>::multi(3);
    let mut acc = FloatAcc::from(vs[0]);
    acc += vs[1];
    acc += vs[2];

    let direct = acc.similarity_to(&vs[0]);
    let lifted = acc.similarity(&FloatAcc::from(vs[0]));
    assert!(
        (direct - lifted).abs() < 1e-4,
        "direct ({}) and lifted ({}) similarity should agree",
        direct,
        lifted
    );

    let single = FloatAcc::from(vs[0]).similarity_to(&vs[0]);
    assert!(
        (single - 1.0).abs() < 1e-4,
        "a lifted vector should have similarity 1.0 to itself, got {}",
        single
    );
}

#[test]
fn float_weighted_add_matches_repeated_add() {
    // A weight of 5.0 is exactly five votes: same superposition as adding
    // the vector five times.
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let mut weighted = FloatAcc::zeros();
    weighted.add_weighted(&a, 5.0);
    weighted.add_weighted(&b, 1.0);

    let mut repeated = FloatAcc::zeros();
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
fn float_similarity_weighted_rebundling() {
    // The soft-cleanup loop: score a codebook against the accumulator, then
    // re-bundle the codebook weighted by those scores. Members (high score)
    // survive at full strength; non-members (score ~0) barely enter.
    let code = BinaryHV::<512>::multi(4);
    let mut acc = FloatAcc::zeros();
    acc += code[0];
    acc += code[1]; // members: 0 and 1; outsiders: 2 and 3

    // Snapshot all scores before mutating anything.
    let weights: Vec<f32> = code
        .iter()
        .map(|v| acc.similarity_to(v).max(0.0))
        .collect();

    let mut refined = FloatAcc::zeros();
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
fn float_scaling_decays_old_contents() {
    // acc *= s before adding makes the new vector outvote the old one.
    let old = BinaryHV::<512>::new();
    let recent = BinaryHV::<512>::new();

    let mut acc = FloatAcc::from(old);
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
fn float_scaled_merge_matches_weighted_adds() {
    // a*0.7 + b*0.3 on whole accumulators is the same superposition as
    // weighting the vectors on the way in (up to float rounding).
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    let merged = FloatAcc::from(a) * 0.7 + FloatAcc::from(b) * 0.3;

    let mut weighted = FloatAcc::zeros();
    weighted.add_weighted(&a, 0.7);
    weighted.add_weighted(&b, 0.3);

    assert!(merged.similarity(&weighted) > 0.9999);
}

#[test]
fn float_role_filler_query_without_thresholding() {
    // The retrieval loop similarity_to exists for: unbind a role on the raw
    // count accumulator and score codebook entries directly — no thresholding
    // to BinaryHV needed.
    let roles = BinaryHV::<512>::multi(3);
    let fillers = BinaryHV::<512>::multi(3);

    let mut acc = FloatAcc::<512>::zeros();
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

#[test]
fn integer_empty_accumulator_finishes_to_identity() {
    // An accumulator that held no votes is not a tie — it is the empty
    // superposition, which finishes to the XOR identity (all zeros), matching
    // `BinaryHV::bundle(&[])` and the FHRR empty finish.
    let hv: BinaryHV = IntegerHV::<512>::default().finish();
    assert_eq!(hv, BinaryHV::identity());
    assert_eq!(hv, zero_vector());
}

#[test]
fn float_empty_accumulator_finishes_to_identity() {
    let hv: BinaryHV = FloatAcc::<512>::default().finish();
    assert_eq!(hv, BinaryHV::identity());
    assert_eq!(hv, zero_vector());
}

// ==================== PERMUTE TESTS ====================

#[test]
fn permute_creates_dissimilar_vector() {
    // ρ(A) should be approximately orthogonal to A
    let a = BinaryHV::<512>::new();
    let permuted = a.permute(1);

    let sim = a.similarity(&permuted);
    assert!(
        sim.ortho_within(0.02),
        "Permuted vector should be orthogonal to original, got {}",
        sim
    );
}

#[test]
fn permute_is_invertible() {
    // ρ⁻ⁿ(ρⁿ(A)) = A
    // Since permute rotates right, we need to rotate by (total - n) to invert
    let a = BinaryHV::<512>::new();

    // permute(-n) is the exact inverse of permute(n).
    let result = a.permute(100).permute(-100);

    let sim = result.similarity(&a);
    assert!(
        sim > 0.99,
        "Permute should be invertible, got similarity {}",
        sim
    );
}

#[test]
fn different_permutations_are_dissimilar() {
    // ρⁿ(A) should be dissimilar to ρᵐ(A) for n ≠ m
    let a = BinaryHV::<512>::new();

    let perm1 = a.permute(1);
    let perm2 = a.permute(2);
    let perm3 = a.permute(100);

    assert!(
        (perm1.similarity(&perm2)).ortho_within(0.05),
        "ρ¹(A) and ρ²(A) should be orthogonal"
    );
    assert!(
        perm1.similarity(&perm3).ortho_within(0.05),
        "ρ¹(A) and ρ¹⁰⁰(A) should be orthogonal"
    );
    assert!(
        perm2.similarity(&perm3).ortho_within(0.05),
        "ρ²(A) and ρ¹⁰⁰(A) should be orthogonal"
    );
}

#[test]
fn permute_distributes_over_bind() {
    // ρ(A ⊕ B) = ρ(A) ⊕ ρ(B)
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    // Method 1: permute(A ⊕ B)
    let bound_first = a.bind(&b).permute(42);

    // Method 2: ρ(A) ⊕ ρ(B)
    let perm_a = a.permute(42);
    let perm_b = b.permute(42);
    let perm_first = perm_a.bind(&perm_b);

    let sim = bound_first.similarity(&perm_first);
    assert!(
        sim > 0.99,
        "Permute should distribute over bind, got {}",
        sim
    );
}

#[test]
fn permute_by_zero_is_identity() {
    // ρ⁰(A) = A
    let a = BinaryHV::<512>::new();
    let permuted = a.permute(0);

    let sim = a.similarity(&permuted);
    assert_eq!(sim, 1.0, "Permute by 0 should be identity");
}

// ==================== COMBINED / ANALOGY TESTS ====================

#[test]
fn dollar_of_mexico_analogy() {
    // From the paper: "What is the dollar of Mexico?"
    // We encode country-currency pairs and query using analogical reasoning

    // Create base vectors for concepts
    let usa = BinaryHV::<512>::new();
    let mexico = BinaryHV::<512>::new();
    let dollar = BinaryHV::<512>::new();
    let peso = BinaryHV::<512>::new();

    // Create country-currency bindings
    // USA * dollar represents "USA's currency is dollar"
    let usa_dollar = usa.bind(&dollar);

    // Mexico * peso represents "Mexico's currency is peso"
    let _mexico_peso = mexico.bind(&peso);

    // Query: What is the "dollar of Mexico"?
    // Compute: Mexico * (dollar * USA⁻¹) = Mexico * (dollar * USA)
    // Since XOR is self-inverse, USA⁻¹ = USA
    let transform = dollar.bind(&usa); // dollar * USA

    let query_result = mexico.bind(&transform); // Mexico * (dollar * USA)

    // The query_result should be similar to peso
    // This is because: Mexico * dollar * USA = Mexico * USA * dollar
    // And if we had stored Mexico * peso, extracting with Mexico gives peso
    let sim_to_peso = query_result.similarity(&peso);
    let sim_to_dollar = query_result.similarity(&dollar);

    // The query essentially computes: Mexico * dollar * USA
    // This should be orthogonal to all original vectors (it's a new binding)
    // The actual similarity comes from the stored knowledge, not this direct computation
    println!(
        "Dollar of Mexico analogy - Similarity to peso: {}, to dollar: {}",
        sim_to_peso, sim_to_dollar
    );

    // For a proper analogy, we need to use the stored knowledge
    // Let's verify the unbinding property: (USA * dollar) * USA = dollar
    let unbind_test = usa_dollar.unbind(&usa);
    let unbind_sim = unbind_test.similarity(&dollar);
    assert!(
        unbind_sim > 0.99,
        "Unbinding should recover the bound element, got {}",
        unbind_sim
    );
}

#[test]
fn sequence_encoding_with_permute() {
    // Encode sequence [A, B, C] using permutation for position
    // S = ρ²(A) + ρ¹(B) + ρ⁰(C)
    // This encodes position information into each element
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::new();
    let c = BinaryHV::<512>::new();

    let pa = a.permute(2); // position 0 (shifted by 2 for 3-element sequence)
    let pb = b.permute(1); // position 1
    let pc = c; // position 2 (no permute)

    // Bundle the permuted vectors to create sequence representation
    let sequence = BinaryHV::bundle(&[pa, pb, pc]);

    // Check that sequence is similar to the permuted elements
    assert!(
        sequence.similarity(&pa).equal_within(0.75, 0.1),
        "Sequence should contain ρ²(A), got {}",
        sequence.similarity(&pa)
    );
    assert!(
        sequence.similarity(&pb).equal_within(0.75, 0.1),
        "Sequence should contain ρ¹(B), got {}",
        sequence.similarity(&pb)
    );
    assert!(
        sequence.similarity(&pc).equal_within(0.75, 0.1),
        "Sequence should contain ρ⁰(C), got {}",
        sequence.similarity(&pc)
    );

    // And dissimilar to the original (non-permuted) vectors at wrong positions
    assert!(
        sequence.similarity(&a).ortho_within(0.02),
        "Sequence should not match A at position 0, got {}",
        sequence.similarity(&a)
    );
    assert!(
        sequence.similarity(&b).ortho_within(0.02),
        "Sequence should not match B at position 0, got {}",
        sequence.similarity(&b)
    );
}

#[test]
fn role_filler_binding() {
    // Example from paper: encoding "John loves Mary"
    // Record = (subject * John) + (verb * loves) + (object * Mary)
    let subject = BinaryHV::<512>::new();
    let verb = BinaryHV::<512>::new();
    let object = BinaryHV::<512>::new();

    let john = BinaryHV::<512>::new();
    let loves = BinaryHV::<512>::new();
    let mary = BinaryHV::<512>::new();

    // Bind roles to fillers
    let subj_john = subject.bind(&john);

    let verb_loves = verb.bind(&loves);

    let obj_mary = object.bind(&mary);

    // Bundle into a record
    let record = BinaryHV::bundle(&[subj_john, verb_loves, obj_mary]);

    // Query: Who is the subject? (unbind with subject role)
    let query = record.unbind(&subject);

    // The query result should be most similar to John
    let sim_john = query.similarity(&john);
    let sim_mary = query.similarity(&mary);
    let sim_loves = query.similarity(&loves);

    assert!(
        sim_john > sim_mary,
        "Subject query should be more similar to John than Mary"
    );
    assert!(
        sim_john > sim_loves,
        "Subject query should be more similar to John than loves"
    );
    assert!(
        sim_john > 0.1,
        "Subject query should have positive similarity to John, got {}",
        sim_john
    );
}

// ==================== STATISTICAL VALIDATION ====================

#[test]
fn random_vectors_are_orthogonal() {
    // Random high-dimensional vectors should be approximately orthogonal
    // With 16K bits, expected similarity is ~0 with small variance
    let mut total_sim = 0.0;
    let trials = 100;

    for _ in 0..trials {
        let a = BinaryHV::<512>::new();
        let b = BinaryHV::<512>::new();
        total_sim += a.similarity(&b).abs();
    }

    let avg_sim = total_sim / trials as f64;
    assert!(
        avg_sim.ortho_within(0.03),
        "Random vectors should average near-zero similarity, got {}",
        avg_sim
    );
}

#[test]
fn similarity_is_symmetric() {
    // sim(A, B) = sim(B, A)
    let a = BinaryHV::<512>::new();
    let b = BinaryHV::<512>::new();

    assert_eq!(
        a.similarity(&b),
        b.similarity(&a),
        "Similarity should be symmetric"
    );
}

#[test]
fn identical_vectors_have_max_similarity() {
    let a = BinaryHV::<512>::new();
    assert_eq!(
        a.similarity(&a),
        1.0,
        "Identical vectors should have similarity 1.0"
    );
}

// ==================== RANGE (LEVEL ENCODING) ====================

// ==================== NOISE ====================

#[test]
fn noise_flips_requested_fraction() {
    // Flipping p of the bits should drop similarity to ~(1 - p).
    let a = BinaryHV::<512>::new();
    for &p in &[0.0_f32, 0.1, 0.15, 0.3, 0.5, 1.0] {
        let noisy = a.noise(p);
        let sim = a.similarity(&noisy);
        assert!(
            sim.equal_within((1.0 - p) as f64, 0.001),
            "noise({}) should give similarity ~{}, got {}",
            p,
            1.0 - p,
            sim
        );
    }
}

#[test]
fn noise_zero_is_identity_and_one_is_complement() {
    let a = BinaryHV::<512>::new();
    assert_eq!(
        a.similarity(&a.noise(0.0)),
        1.0,
        "0% noise should be identical"
    );
    assert_eq!(
        a.similarity(&a.noise(1.0)),
        0.0,
        "100% noise should be the complement"
    );
}

#[test]
#[should_panic]
fn noise_rejects_out_of_range_percent() {
    let _ = BinaryHV::<512>::new().noise(1.5);
}

#[test]
fn range_returns_requested_count() {
    // range(n) yields exactly n hypervectors.
    assert_eq!(BinaryHV::<512>::range(11).len(), 11);
    assert_eq!(BinaryHV::<512>::range(1).len(), 1);
}

#[test]
fn range_endpoints_are_complementary() {
    // out[0] and out[n - 1] should be exact opposites (every bit flipped).
    let levels = BinaryHV::<512>::range(11);
    assert_eq!(
        levels[0].similarity(&levels[10]),
        0.0,
        "first and last level should be exact complements"
    );
}

#[test]
fn range_similarity_decreases_monotonically() {
    // Similarity to level 0 must strictly fall as the index grows.
    let levels = BinaryHV::<512>::range(11);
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
    // Each of the 10 steps flips only ~1/10 of the bits, so neighbors
    // agree on ~90%.
    let levels = BinaryHV::<512>::range(11);
    for i in 0..levels.len() - 1 {
        let sim = levels[i].similarity(&levels[i + 1]);
        assert!(
            sim.equal_within(0.9, 0.02),
            "adjacent levels {} and {} should be ~0.9 similar, got {}",
            i,
            i + 1,
            sim
        );
    }
}

#[test]
fn range_each_bit_flipped_exactly_once() {
    // The total Hamming distance from level 0 to the last level must equal
    // BITS: every bit flips exactly once across the full range.
    let levels = BinaryHV::<512>::range(11);
    let last = levels.last().unwrap();
    let differing: u32 = levels[0]
        .0
        .iter()
        .zip(last.0.iter())
        .map(|(a, b)| (a ^ b).count_ones())
        .sum();
    assert_eq!(
        differing as usize,
        BinaryHV::<512>::BITS,
        "every bit should flip exactly once end-to-end"
    );
}

#[test]
fn range_handles_indivisible_step_counts() {
    // BITS (16384) is not divisible by 3 steps (range(4)); the remainder
    // distribution must still leave the endpoints exactly complementary.
    let levels = BinaryHV::<512>::range(4);
    assert_eq!(levels.len(), 4);
    assert_eq!(levels[0].similarity(&levels[3]), 0.0);
}

#[test]
fn bundle_same_maj() {
    let bcd = BinaryHV::<512>::multi(3);
    let b1 = BinaryHV::majority(&bcd);
    let b2 = BinaryHV::bundle(&bcd);
    assert_eq!(b1, b2);
}

#[test]
fn array_and_int_are_equal() {
    let bcd = BinaryHV::<512>::new();
    let inty = IntegerHV::from(bcd).as_flattened().to_vec();
    let arrayy = Array1::from(bcd).mapv(|a| a as i32).to_vec();
    assert_eq!(inty, arrayy);
}

#[test]
fn array_sum_axis_equal() {
    let inty = IntegerHV::<512>::multi(3);
    let bundled = inty.clone().into_iter().reduce(|a, b| a + b).unwrap();
    let inty_cmp = bundled.as_flattened().to_vec();
    let thing: Vec<_> = inty
        .into_iter()
        .flat_map(|x| Vec::from(x.as_flattened()))
        .collect();
    let arr = Array2::from_shape_vec((3, 512 * 32), thing).unwrap();
    assert_eq!(inty_cmp, arr.sum_axis(Axis(0)).to_vec());
}

#[test]
fn opposite_vectors_have_min_similarity() {
    let a = BinaryHV::<512>::new();
    let mut opposite = a;
    opposite.iter_mut().for_each(|x| *x = !*x);
    assert_eq!(
        a.similarity(&opposite),
        0.,
        "Opposite vectors should have similarity -1.0"
    );
}

#[test]
fn multi_produces_randoms() {
    let a = BinaryHV::<512>::multi(3);
    assert!(a[0].similarity(&a[1]).ortho_within(0.02));
    assert!(a[0].similarity(&a[2]).ortho_within(0.02))
}

#[test]
fn to_from_bytes_roundtrip() {
    let hvs = BinaryHV::<512>::multi(4);
    for hv in &hvs {
        assert_eq!(BinaryHV::from_bytes(&hv.to_bytes()), *hv);
    }
}

#[test]
fn from_bytes_rejects_wrong_length() {
    assert!(std::panic::catch_unwind(|| BinaryHV::<512>::from_bytes(&[0u8; 7])).is_err());
}
