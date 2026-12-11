//! Space-filling samples of the unit cube (start designs of surrogate models).

/// SplitMix64 pseudo-random generator (Steele, Lea & Flood, "Fast splittable pseudorandom
/// number generators", OOPSLA 2014; constants of Vigna's reference implementation). Small,
/// portable and fully deterministic: the same seed gives the same stream on every target.
#[derive(Debug, Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1) with 53 random bits.
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in [0, n) (n ≥ 1), by rejection so that there is no modulo bias.
    fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % n) as usize;
            }
        }
    }
}

/// Latin hypercube sample of `n` points in the unit cube [0, 1)^`dims` (dimensionless).
///
/// Every dimension is cut into `n` strata [k/n, (k+1)/n); each stratum holds exactly one
/// point, at a uniformly random position inside it, and the strata are paired across
/// dimensions by independent random permutations (McKay, Beckman & Conover, Technometrics 21
/// (1979) 239–245). Permutations are Fisher–Yates shuffles (Knuth, TAOCP vol. 2, Algorithm
/// 3.4.2 P) driven by SplitMix64 seeded with `seed`, so the sample is deterministic: the same
/// `(n, dims, seed)` gives the same points on every platform.
///
/// Returns `n` vectors of length `dims` (empty for `n = 0`). Pure numerics, no allocation
/// beyond the result.
pub fn latin_hypercube(n: usize, dims: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = SplitMix64(seed);
    let mut out = vec![vec![0.0; dims]; n];
    if n == 0 {
        return out;
    }
    // Largest f64 below 1: (k + r)/n can round up to 1.0 for k = n − 1 and r close to 1.
    let below_one = f64::from_bits(1.0f64.to_bits() - 1);
    let inv_n = 1.0 / n as f64;
    let mut perm: Vec<usize> = (0..n).collect();
    for j in 0..dims {
        for (k, p) in perm.iter_mut().enumerate() {
            *p = k;
        }
        for i in (1..n).rev() {
            let k = rng.below(i + 1);
            perm.swap(i, k);
        }
        for (i, point) in out.iter_mut().enumerate() {
            point[j] = ((perm[i] as f64 + rng.next_f64()) * inv_n).min(below_one);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Defining property (McKay et al. 1979): per dimension exactly one point per stratum.
    #[test]
    fn one_point_per_stratum_in_every_dimension() {
        for (n, dims) in [(1, 1), (7, 3), (40, 2), (120, 6), (1000, 4)] {
            let s = latin_hypercube(n, dims, 12345);
            assert_eq!(s.len(), n);
            for j in 0..dims {
                let mut hits = vec![0usize; n];
                for p in &s {
                    assert_eq!(p.len(), dims);
                    assert!((0.0..1.0).contains(&p[j]), "{}", p[j]);
                    hits[(p[j] * n as f64).floor() as usize] += 1;
                }
                assert!(hits.iter().all(|&h| h == 1), "n = {n}, dim {j}");
            }
        }
    }

    #[test]
    fn same_seed_same_sample_other_seed_other_sample() {
        let a = latin_hypercube(50, 4, 7);
        let b = latin_hypercube(50, 4, 7);
        let c = latin_hypercube(50, 4, 8);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(latin_hypercube(0, 3, 1).is_empty());
    }

    /// The SplitMix64 stream matches the reference implementation (Vigna, splitmix64.c):
    /// seed 0 gives 0xE220A8397B1DCDAF as the first output.
    #[test]
    fn splitmix_matches_reference_value() {
        let mut r = SplitMix64(0);
        assert_eq!(r.next_u64(), 0xE220_A839_7B1D_CDAF);
    }
}
