use std::{array, collections::HashMap, hash::{Hash, Hasher}, ops::{BitXor, BitXorAssign, ShrAssign}};
use rand::prelude::*;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};

pub trait HDC: BitXor<Output = Self> + Sized + Copy {
    /// Create a new random hypervector.
    fn new() -> Self;
    fn bundle(self, rhs: Vec<Self>) -> Self where Self: Sized;
    fn bind(self, rhs: Self) -> Self {
        self ^ rhs
    }
    fn permute(&mut self, value: u64);
    /// Compute similarity between two hypervectors.
    /// Returns a value from -1.0 (opposite) to 1.0 (identical).
    fn similarity(&self, other: &Self) -> f64;
}

trait Helper{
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

#[derive(Clone, PartialEq, Eq, Copy)]
pub struct BinaryHV(pub [u64; 256]);

impl Hash for BinaryHV {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl Default for BinaryHV {
    fn default() -> Self {
        Self::new()
    }
}

impl BitXor for BinaryHV {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> BinaryHV {
        let mut v = vec![];
        self.0.into_par_iter().zip(rhs.0).map(|(a, b)| a ^ b).collect_into_vec(&mut v);
        Self(*v.as_array::<256>().unwrap())
    }
}

// impl BitOr for BinaryHV {
//     type Output = Self;
//     fn bitor(self, rhs: Self) -> Self::Output {
//         Self([self.0[0] | rhs.0[0], self.0[1] | rhs.0[1]])
//     }
// }
//
// impl BitAnd for BinaryHV {
//     type Output = Self;
//     fn bitand(self, rhs: Self) -> Self::Output {
//         Self([self.0[0] & rhs.0[0], self.0[1] & rhs.0[1]])
//     }
// }

// impl Shl<u64> for BinaryHV {
//     type Output = BinaryHV;
//     fn shl(self, rhs: u64) -> Self::Output {
//         let mut deshift = self.0.clone().map(|x| x >> (64 - rhs));
//         deshift.rotate_left(1);
//         let shift = self.0.map(|x| x << rhs);
//         shift | deshift
//     }
// }

impl ShrAssign<u64> for BinaryHV {
    fn shr_assign(&mut self, rhs: u64) {
        if rhs == 0 {
            return; // No shift needed
        }
        let mut deshift = self.0.map(|x| x << (64 - rhs));
        deshift.rotate_right(1);
        let shift = self.0.map(|x| x >> rhs);
        let mut iter = shift.iter().zip(deshift.iter()).map(|(x,y)| x | y);
        let neww: [u64;256] = array::from_fn(|_| iter.next().unwrap());
        self.0 = neww;
    }
}

impl HDC for BinaryHV {
    fn new() -> Self {
        let mut rng = rand::rng();
        let arr: [u64; 256] = rng.random();
        Self(arr)
    }

    fn bundle(self, mut rhs: Vec<Self>) -> Self {
        rhs.push(self);
        majority_vote(rhs.as_slice())
    }

    // rotate elements right by value/64, then shift right by value % 64. But now I need to push
    // right hand elements from the first SIMD element to the second
    fn permute(&mut self, value: u64) {
        let rotation = value / 64;
        self.0.rotate_right(rotation as usize);
        *self >>= value % 64;
    }

    /// Compute similarity using normalized Hamming distance.
    /// Returns a value from 0 (opposite) to 1.0 (identical).
    fn similarity(&self, other: &Self) -> f64 {
        let total_bits = 256 * 64; // 16,384 bits
        let matching_bits: u32 = self.0.par_iter()
            .zip(other.0)
            .map(|(x, y)| (!(x ^ y)).count_ones())
            .sum();
        // Normalize: 0 matches = -1.0, all matches = 1.0
        matching_bits as f64 / total_bits as f64
    }
}

/// An associative memory that stores key-value pairs where keys are hypervectors.
/// Retrieval is based on similarity matching rather than exact hashing.
pub struct AssociatedMemory<K: HDC + Hash + Eq, V> {
    memory: HashMap<K, V>,
}

impl<K: HDC + Hash + Eq, V> AssociatedMemory<K, V> {
    /// Create a new empty associative memory.
    pub fn new() -> Self {
        Self {
            memory: HashMap::new(),
        }
    }

    /// Insert a value into the memory with a newly generated random key.
    /// Returns a reference to the newly created key.
    pub fn insert(&mut self, value: V) -> K {
        let key = K::new();
        self.memory.insert(key, value);
        key
    }

    /// Retrieve the value associated with the key most similar to the query.
    /// Returns None if the memory is empty.
    pub fn retrieve(&self, query: &K) -> &V {
        self.memory
            .iter()
            .max_by(|(k1, _), (k2, _)| {
                query.similarity(k1)
                    .partial_cmp(&query.similarity(k2))
                    .unwrap()
            })
            .map(|(_, v)| v).unwrap()
    }

    /// Returns the number of entries in the memory.
    pub fn len(&self) -> usize {
        self.memory.len()
    }

    /// Returns true if the memory is empty.
    pub fn is_empty(&self) -> bool {
        self.memory.is_empty()
    }
}

impl<K: HDC + Hash + Eq, V> Default for AssociatedMemory<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

pub fn majority_vote(vectors: &[BinaryHV]) -> BinaryHV {
    let n = vectors.len();
    if n == 0 { return BinaryHV([0; 256]); }

    let even = n % 2 == 0;
    let mut rng = rand::rng();

    // 1. Calculate required depth (number of bits needed to store N)
    // e.g., if N=1000, we need 10 bits (2^10 = 1024)
    let depth = (64 - n.leading_zeros()) as usize;
    
    // The threshold for a strict majority (> N/2)
    let threshold = n / 2;

    let mut result = [0u64; 256];

    let mut accumulators = [0u64; 64];
    // 2. Process one u64-lane (64 horizontal bits) at a time
    for i in 0..256 {
        // Our "vertical counter" for this lane.
        // accumulators[0] stores the 1s bit of the sum
        // accumulators[1] stores the 2s bit of the sum, etc.
        // We re-use this vector for every lane to avoid allocation overhead.
        accumulators[..depth].fill(0);

        // --- PHASE A: Vertical Addition ---
        for vector in vectors {
            let mut carry = vector.0[i];
            
            // Add 'carry' to the number stored in 'accumulators'
            for bit in 0..depth {
                let a = accumulators[bit];
                // Half-adder logic: Sum = A ^ B; Carry = A & B
                accumulators[bit] = a ^ carry; 
                carry = a & carry;

                // Optimization: If carry is zero, the addition chain stops early
                if carry == 0 { break; }
            }
        }

        // --- PHASE B: Vertical Comparison (Sum > Threshold) ---
        let mut majority_mask = 0u64;     // Bits that are DEFINITELY > threshold
        let mut undecided_mask = !0u64;   // Bits where we aren't sure yet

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
            
            // If all 64 lanes are decided, stop comparing
            if undecided_mask == 0 { break; }
        }

        // --- PHASE C: Random tiebreaker for even-count ties ---
        // When n is even, bit positions with count == n/2 remain in
        // undecided_mask (sum == threshold, so neither > nor <).
        // Break these ties randomly (50/50) to avoid systematic bias.
        if even && undecided_mask != 0 {
            let tiebreaker: u64 = rng.random();
            majority_mask |= undecided_mask & tiebreaker;
        }

        result[i] = majority_mask;
    }

    BinaryHV(result)
}

#[cfg(test)]
mod hdc_property_tests {
    use super::*;

    // Helper: Create a zero vector
    fn zero_vector() -> BinaryHV {
        BinaryHV([0u64; 256])
    }

    // ==================== BIND TESTS ====================

    #[test]
    fn bind_self_inverse() {
        // A ⊕ A = 0
        let a = BinaryHV::new();
        let result = a.bind(a);
        
        let zero = zero_vector();
        assert_eq!(result.similarity(&zero), 1.0, "A XOR A should equal zero vector");
    }

    #[test]
    fn bind_with_zero_is_identity() {
        // A ⊕ 0 = A
        let a = BinaryHV::new();
        let result = a.bind(zero_vector());
        
        assert_eq!(result.similarity(&a), 1.0, "A XOR 0 should equal A");
    }

    #[test]
    fn bind_is_reversible() {
        // (A ⊕ B) ⊕ B = A
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        let result = a.bind(b).bind(b);
        
        assert_eq!(result.similarity(&a), 1.0, "(A XOR B) XOR B should equal A");
    }

    #[test]
    fn bind_is_commutative() {
        // A ⊕ B = B ⊕ A
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        let ab = a.bind(b);
        
        let ba = b.bind(a);
        
        assert_eq!(ab.similarity(&ba), 1.0, "A XOR B should equal B XOR A");
    }

    #[test]
    fn bind_produces_dissimilar_result() {
        // A ⊕ B should be approximately orthogonal to both A and B
        // For random vectors, expect similarity near 0.0
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        let bound = a.bind(b);
        
        let sim_to_a = bound.similarity(&a);
        let sim_to_b = bound.similarity(&b);
        
        // With 16K bits, similarity should be very close to 0 (within ~0.05)
        assert!(sim_to_a.ortho_within(0.05), "Bound result should be orthogonal to A, got {}", sim_to_a);
        assert!(sim_to_b.ortho_within(0.05), "Bound result should be orthogonal to B, got {}", sim_to_b);
    }

    #[test]
    fn bind_preserves_similarity_structure() {
        // If A is similar to A', then A⊕B is similar to A'⊕B
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        // Create A' by flipping only ~10% of bits in A (making them similar)
        let mut a_prime = a;
        for i in 0..26 { // ~10% of 256 elements
            a_prime.0[i] = !a_prime.0[i];
        }
        
        let a_sim_a_prime = a.similarity(&a_prime);
        
        let ba = a.bind(b);
        
        let b_a_prime = a_prime.bind(b);
        
        let ba_sim_b_a_prime = ba.similarity(&b_a_prime);
        
        // The similarity should be preserved (approximately equal)
        assert!(a_sim_a_prime.equal_within(ba_sim_b_a_prime, 0.02),
            "Bind should preserve similarity: original={}, bound={}", a_sim_a_prime, ba_sim_b_a_prime);
    }

    // ==================== BUNDLE TESTS ====================

    #[test]
    fn bundle_result_similar_to_inputs() {
        // Bundle of A, B, C should be similar to each of them
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        let c = BinaryHV::new();
        
        let result = a.bundle(vec![b, c]);
        
        let sim_a = result.similarity(&a);
        let sim_b = result.similarity(&b);
        let sim_c = result.similarity(&c);
        
        // With 3 vectors, each should have ~1/3 influence
        // Expected similarity around 0.33 (1/3 of bits match beyond random)
        assert!(sim_a.equal_within(0.75, 0.1), "Bundle should be similar to A, got {}", sim_a);
        assert!(sim_b.equal_within(0.75, 0.1), "Bundle should be similar to B, got {}", sim_b);
        assert!(sim_c.equal_within(0.75, 0.1), "Bundle should be similar to C, got {}", sim_c);
    }

    #[test]
    fn bundle_weighted_by_frequency() {
        // If we bundle 5 copies of A and 1 copy of B,
        // result should be more similar to A than to B
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        let mut result = a;
        let bund = result.bundle(vec![a, a, a, a, b]);
        
        let sim_a = bund.similarity(&a);
        let sim_b = bund.similarity(&b);
        
        // A appears 5 times (including self), B appears 1 time
        // Result should be much more similar to A
        assert!(sim_a > 0.9, "Result should be very similar to A (5 copies), got {}", sim_a);
        assert!(sim_b.ortho_within(0.1), "Result should be less similar to B (1 copy), got {}", sim_b);
        assert!(sim_a > sim_b, "Similarity to A should exceed similarity to B");
    }

    #[test]
    fn bundle_single_vector_approximately_unchanged() {
        // Bundling just one vector should return (approximately) that vector
        // Note: Current impl adds self, so it's bundling 2 copies
        let a = BinaryHV::new();
        let result = a;
        let bund = result.bundle(vec![]); // bundles with just self
        
        let sim = bund.similarity(&a);
        assert!(sim > 0.99, "Bundling single vector should preserve it, got {}", sim);
    }

    #[test]
    fn bundle_is_dissimilar_to_non_members() {
        // Bundle of A, B, C should be dissimilar to D (not in the bundle)
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        let c = BinaryHV::new();
        let d = BinaryHV::new(); // not in bundle
        
        let result = a;
        let bund = result.bundle(vec![b, c]);
        
        let sim_d = bund.similarity(&d);
        
        // D should be approximately orthogonal to the bundle
        assert!(sim_d.ortho_within(0.01), "Bundle should be orthogonal to non-member D, got {}", sim_d);
    }

    // ==================== PERMUTE TESTS ====================

    #[test]
    fn permute_creates_dissimilar_vector() {
        // ρ(A) should be approximately orthogonal to A
        let a = BinaryHV::new();
        let mut permuted = a;
        permuted.permute(1);
        
        let sim = a.similarity(&permuted);
        assert!(sim.ortho_within(0.01), "Permuted vector should be orthogonal to original, got {}", sim);
    }

    #[test]
    fn permute_is_invertible() {
        // ρ⁻ⁿ(ρⁿ(A)) = A
        // Since permute rotates right, we need to rotate by (total - n) to invert
        let a = BinaryHV::new();
        let total_bits: u64 = 256 * 64;
        
        let mut result = a;
        result.permute(100); // rotate right by 100
        result.permute(total_bits - 100); // rotate right by (total - 100) = rotate left by 100
        
        let sim = result.similarity(&a);
        assert!(sim > 0.99, "Permute should be invertible, got similarity {}", sim);
    }


    #[test]
    fn different_permutations_are_dissimilar() {
        // ρⁿ(A) should be dissimilar to ρᵐ(A) for n ≠ m
        let a = BinaryHV::new();
        
        let mut perm1 = a;
        perm1.permute(1);
        
        let mut perm2 = a;
        perm2.permute(2);
        
        let mut perm3 = a;
        perm3.permute(100);
        
        assert!((perm1.similarity(&perm2)).ortho_within(0.05), "ρ¹(A) and ρ²(A) should be orthogonal");
        assert!(perm1.similarity(&perm3).ortho_within(0.05), "ρ¹(A) and ρ¹⁰⁰(A) should be orthogonal");
        assert!(perm2.similarity(&perm3).ortho_within(0.05), "ρ²(A) and ρ¹⁰⁰(A) should be orthogonal");
    }

    #[test]
    fn permute_distributes_over_bind() {
        // ρ(A ⊕ B) = ρ(A) ⊕ ρ(B)
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        // Method 1: permute(A ⊕ B)
        let mut bound_first = a.bind(b);
        bound_first.permute(42);
        
        // Method 2: ρ(A) ⊕ ρ(B)
        let mut perm_a = a;
        perm_a.permute(42);
        let mut perm_b = b;
        perm_b.permute(42);
        let perm_first = perm_a.bind(perm_b);
        
        let sim = bound_first.similarity(&perm_first);
        assert!(sim > 0.99, "Permute should distribute over bind, got {}", sim);
    }

    #[test]
    fn permute_by_zero_is_identity() {
        // ρ⁰(A) = A
        let a = BinaryHV::new();
        let mut permuted = a;
        permuted.permute(0);
        
        let sim = a.similarity(&permuted);
        assert_eq!(sim, 1.0, "Permute by 0 should be identity");
    }

    // ==================== COMBINED / ANALOGY TESTS ====================

    #[test]
    fn dollar_of_mexico_analogy() {
        // From the paper: "What is the dollar of Mexico?"
        // We encode country-currency pairs and query using analogical reasoning
        
        // Create base vectors for concepts
        let usa = BinaryHV::new();
        let mexico = BinaryHV::new();
        let dollar = BinaryHV::new();
        let peso = BinaryHV::new();
        
        // Create country-currency bindings
        // USA * dollar represents "USA's currency is dollar"
        let usa_dollar = usa.bind(dollar);
        
        // Mexico * peso represents "Mexico's currency is peso"
        let mexico_peso = mexico.bind(peso);
        
        // Query: What is the "dollar of Mexico"?
        // Compute: Mexico * (dollar * USA⁻¹) = Mexico * (dollar * USA)
        // Since XOR is self-inverse, USA⁻¹ = USA
        let transform = dollar.bind(usa); // dollar * USA
        
        let mut query_result = mexico.bind(transform); // Mexico * (dollar * USA)
        
        // The query_result should be similar to peso
        // This is because: Mexico * dollar * USA = Mexico * USA * dollar
        // And if we had stored Mexico * peso, extracting with Mexico gives peso
        let sim_to_peso = query_result.similarity(&peso);
        let sim_to_dollar = query_result.similarity(&dollar);
        
        // The query essentially computes: Mexico * dollar * USA
        // This should be orthogonal to all original vectors (it's a new binding)
        // The actual similarity comes from the stored knowledge, not this direct computation
        println!("Dollar of Mexico analogy - Similarity to peso: {}, to dollar: {}", sim_to_peso, sim_to_dollar);
        
        // For a proper analogy, we need to use the stored knowledge
        // Let's verify the unbinding property: (USA * dollar) * USA = dollar
        let mut unbind_test = usa_dollar.bind(usa);
        let unbind_sim = unbind_test.similarity(&dollar);
        assert!(unbind_sim > 0.99, "Unbinding should recover the bound element, got {}", unbind_sim);
    }

    #[test]
    fn sequence_encoding_with_permute() {
        // Encode sequence [A, B, C] using permutation for position
        // S = ρ²(A) + ρ¹(B) + ρ⁰(C)
        // This encodes position information into each element
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        let c = BinaryHV::new();
        
        let mut pa = a;
        pa.permute(2); // position 0 (shifted by 2 for 3-element sequence)
        
        let mut pb = b;
        pb.permute(1); // position 1
        
        let pc = c; // position 2 (no permute)
        
        // Bundle the permuted vectors to create sequence representation
        let mut sequence = pa;
        sequence = sequence.bundle(vec![pb, pc]);
        
        // Check that sequence is similar to the permuted elements
        assert!(sequence.similarity(&pa).equal_within(0.75, 0.1), "Sequence should contain ρ²(A), got {}", sequence.similarity(&pa));
        assert!(sequence.similarity(&pb).equal_within(0.75, 0.1), "Sequence should contain ρ¹(B), got {}", sequence.similarity(&pb));
        assert!(sequence.similarity(&pc).equal_within(0.75, 0.1), "Sequence should contain ρ⁰(C), got {}", sequence.similarity(&pc));
        
        // And dissimilar to the original (non-permuted) vectors at wrong positions
        assert!(sequence.similarity(&a).ortho_within(0.01), "Sequence should not match A at position 0, got {}", sequence.similarity(&a));
        assert!(sequence.similarity(&b).ortho_within(0.01), "Sequence should not match B at position 0, got {}", sequence.similarity(&b));
    }

    #[test]
    fn role_filler_binding() {
        // Example from paper: encoding "John loves Mary"
        // Record = (subject * John) + (verb * loves) + (object * Mary)
        let subject = BinaryHV::new();
        let verb = BinaryHV::new();
        let object = BinaryHV::new();
        
        let john = BinaryHV::new();
        let loves = BinaryHV::new();
        let mary = BinaryHV::new();
        
        // Bind roles to fillers
        let subj_john = subject.bind(john);
        
        let verb_loves = verb.bind(loves);
        
        let obj_mary = object.bind(mary);
        
        // Bundle into a record
        let record = subj_john.bundle(vec![verb_loves, obj_mary]);
        
        // Query: Who is the subject? (unbind with subject role)
        let query = record.bind(subject);
        
        // The query result should be most similar to John
        let sim_john = query.similarity(&john);
        let sim_mary = query.similarity(&mary);
        let sim_loves = query.similarity(&loves);
        
        assert!(sim_john > sim_mary, "Subject query should be more similar to John than Mary");
        assert!(sim_john > sim_loves, "Subject query should be more similar to John than loves");
        assert!(sim_john > 0.1, "Subject query should have positive similarity to John, got {}", sim_john);
    }

    // ==================== STATISTICAL VALIDATION ====================

    #[test]
    fn random_vectors_are_orthogonal() {
        // Random high-dimensional vectors should be approximately orthogonal
        // With 16K bits, expected similarity is ~0 with small variance
        let mut total_sim = 0.0;
        let trials = 100;
        
        for _ in 0..trials {
            let a = BinaryHV::new();
            let b = BinaryHV::new();
            total_sim += a.similarity(&b).abs();
        }
        
        let avg_sim = total_sim / trials as f64;
        assert!(avg_sim.ortho_within(0.03), "Random vectors should average near-zero similarity, got {}", avg_sim);
    }

    #[test]
    fn similarity_is_symmetric() {
        // sim(A, B) = sim(B, A)
        let a = BinaryHV::new();
        let b = BinaryHV::new();
        
        assert_eq!(a.similarity(&b), b.similarity(&a), "Similarity should be symmetric");
    }

    #[test]
    fn identical_vectors_have_max_similarity() {
        let a = BinaryHV::new();
        assert_eq!(a.similarity(&a), 1.0, "Identical vectors should have similarity 1.0");
    }

    #[test]
    fn opposite_vectors_have_min_similarity() {
        let a = BinaryHV::new();
        let mut opposite = a;
        // Flip all bits
        for i in 0..256 {
            opposite.0[i] = !opposite.0[i];
        }
        assert_eq!(a.similarity(&opposite), 0., "Opposite vectors should have similarity -1.0");
    }
}
