//! Reuse of linear systems in the switching transient: factors of recurring matrices, and the
//! solution of such a system as an explicit linear map.
//!
//! The step length comes from a ladder and the switch states repeat every period, so a run solves few
//! different systems many times ([`super::switching`], "Factor reuse"). In a circuit of linear
//! elements the solution of one system (node voltages and element currents) is linear in its inputs:
//! the states and their derivatives at the step start, and the source values,
//!
//! ```text
//! s = P·u,  u = (x₁ … x_n, y₁ … y_n, 1, V_1(t) …)
//! ```
//!
//! ([`LinearMap`]; the 1 stands for all constant sources and forward drops). P is the state-transition
//! form of the companion models (L. O. Chua, P.-M. Lin, *Computer-Aided Analysis of Electronic
//! Circuits*, Prentice-Hall 1975, ch. 8 and 10). Its columns are solutions of the same system for
//! unit inputs, so P·u is the solution up to rounding, without assembling the right-hand side,
//! substitution and the evaluation of every element. A system that has been solved as often as P has
//! columns gets its P: at that point building it costs what has been spent, so at most twice the
//! effort is lost where the system does not come back.

use super::lu::Lu;
use crate::Result;

/// Most LU factorisations kept per cache of [`super::Circuit::switching_transient`] (count; one cache
/// for the step system, one for the consistent solutions; module docs of [`super::switching`], "Factor
/// reuse"). After each event of a converter the steps climb the step ladder again in each switch
/// state, so a few dozen (step, state) pairs recur every switching period.
pub(super) const LU_CACHE_ENTRIES: usize = 64;

/// Most stored entries per cache (count, summed over its factorisations, L and U, and maps):
/// about 32 MiB of values and indices per cache, about 96 MiB for both caches of a run and its factors of
/// event steps, which have the same limit (kept moderate for mobile devices). Large circuits keep fewer than [`LU_CACHE_ENTRIES`]
/// factorisations (at least one).
pub(super) const LU_CACHE_MAX_NNZ: usize = 1 << 21;

/// Largest number of values of a [`LinearMap`] (count, rows × columns): beyond it the substitution
/// with the sparse factors is not slower.
pub(super) const MAX_MAP_VALUES: usize = 1 << 14;

/// A dense linear map s = P·u (module docs), column by column.
///
/// When `active_rows` is `Some`, only the listed indices of `out` are stored and updated,
/// skipping unrecorded resistors/sources during transient stepping.
pub(super) struct LinearMap {
    rows: usize,
    /// Indices of `out` corresponding to stored rows `0..rows`; `None` means all `0..rows`.
    active_rows: Option<Vec<usize>>,
    /// Input of every stored column; columns of zeros are left out.
    inputs: Vec<usize>,
    /// Column-major.
    values: Vec<f64>,
}

impl LinearMap {
    /// Map with `rows` outputs and `inputs` inputs; `column` writes the outputs for the unit input k.
    pub fn build(
        rows: usize,
        inputs: usize,
        column: impl FnMut(usize, &mut [f64]) -> Result<()>,
    ) -> Result<Self> {
        Self::build_rows(None, rows, inputs, column)
    }

    /// Map restricted to `active_rows` (if `Some`), otherwise all `rows` outputs.
    pub fn build_rows(
        active_rows: Option<Vec<usize>>,
        rows: usize,
        inputs: usize,
        mut column: impl FnMut(usize, &mut [f64]) -> Result<()>,
    ) -> Result<Self> {
        let stored_rows = active_rows.as_ref().map_or(rows, Vec::len);
        let mut map = Self {
            rows: stored_rows,
            active_rows,
            inputs: Vec::with_capacity(inputs),
            values: Vec::with_capacity(stored_rows * inputs),
        };
        for k in 0..inputs {
            let start = map.values.len();
            map.values.resize(start + stored_rows, 0.0);
            column(k, &mut map.values[start..])?;
            if map.values[start..].iter().any(|v| *v != 0.0) {
                map.inputs.push(k);
            } else {
                map.values.truncate(start);
            }
        }
        Ok(map)
    }

    /// Stored values (count).
    pub fn size(&self) -> usize {
        self.values.len()
    }

    /// `out` = P·`u` (dense, `out.len() == self.rows`).
    pub fn apply(&self, u: &[f64], out: &mut [f64]) {
        if self.rows == 0 {
            return;
        }
        // Four columns at a time: one pass over `out` instead of four.
        let (inputs, rest_inputs) = self.inputs.as_chunks::<4>();
        let mut columns = self.values.chunks_exact(4 * self.rows);
        let mut initialized = false;
        for (k, c) in inputs.iter().zip(&mut columns) {
            let u = [u[k[0]], u[k[1]], u[k[2]], u[k[3]]];
            let (c0, c) = c.split_at(self.rows);
            let (c1, c) = c.split_at(self.rows);
            let (c2, c3) = c.split_at(self.rows);
            let c = c0.iter().zip(c1).zip(c2.iter().zip(c3));
            if !initialized {
                for (o, ((a, b), (c, d))) in out.iter_mut().zip(c) {
                    *o = a * u[0] + b * u[1] + c * u[2] + d * u[3];
                }
                initialized = true;
            } else {
                for (o, ((a, b), (c, d))) in out.iter_mut().zip(c) {
                    *o += a * u[0] + b * u[1] + c * u[2] + d * u[3];
                }
            }
        }
        let rest = columns.remainder().chunks_exact(self.rows.max(1));
        if !initialized {
            let mut it = rest_inputs.iter().zip(rest);
            if let Some((&k, c)) = it.next() {
                let uk = u[k];
                for (o, a) in out.iter_mut().zip(c) {
                    *o = a * uk;
                }
                for (&k, c) in it {
                    let uk = u[k];
                    for (o, a) in out.iter_mut().zip(c) {
                        *o += a * uk;
                    }
                }
            } else {
                out.fill(0.0);
            }
        } else {
            for (&k, c) in rest_inputs.iter().zip(rest) {
                let uk = u[k];
                for (o, a) in out.iter_mut().zip(c) {
                    *o += a * uk;
                }
            }
        }
    }

    /// Applies the map into `out`, using `buf` as scratch when `active_rows` is `Some`.
    /// Returns true if every entry written is finite.
    pub fn apply_into(&self, u: &[f64], buf: &mut Vec<f64>, out: &mut [f64]) -> bool {
        if let Some(rows) = &self.active_rows {
            buf.resize(self.rows, 0.0);
            self.apply(u, buf);
            let mut finite = true;
            for (&r, &v) in rows.iter().zip(buf.iter()) {
                out[r] = v;
                finite &= v.is_finite();
            }
            finite
        } else {
            self.apply(u, out);
            out.iter().all(|v| v.is_finite())
        }
    }
}

/// Factors of one system, with its map once it has one.
pub(super) struct Entry<K> {
    key: K,
    pub lu: Lu,
    pub map: Option<LinearMap>,
    /// Solutions so far (count).
    pub uses: usize,
    /// Value of [`FactorCache::clock`] at the last use.
    last_use: u64,
}

impl<K> Entry<K> {
    fn size(&self) -> usize {
        self.lu.nnz() + self.map.as_ref().map_or(0, LinearMap::size)
    }
}

/// The most recently used factors of a system (at most [`LU_CACHE_ENTRIES`] and
/// [`LU_CACHE_MAX_NNZ`] stored entries) under a key that determines the matrix. Step system: step
/// length (bits), the rule of the non-stiff rows (trapezoidal, or backward Euler for an SDIRK stage),
/// the switch states (the stiff off-state loops, backward Euler, are a function of the switch states)
/// and the segments of the non-linear elements. Consistent system: switch states, relaxed elements
/// and segments.
pub(super) struct FactorCache<K> {
    entries: Vec<Entry<K>>,
    /// The entry of the last [`Self::lookup`] or [`Self::insert`].
    current: usize,
    clock: u64,
    /// Stored values of `entries` (count).
    size: usize,
}

impl<K> Default for FactorCache<K> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            current: 0,
            clock: 0,
            size: 0,
        }
    }
}

impl<K> FactorCache<K> {
    /// Makes the entry whose key satisfies `is_key` the current one; false if none is cached.
    pub fn lookup(&mut self, is_key: impl Fn(&K) -> bool) -> bool {
        // Mostly the same system as before.
        let same = self
            .entries
            .get(self.current)
            .is_some_and(|e| is_key(&e.key));
        if !same {
            match self.entries.iter().position(|e| is_key(&e.key)) {
                Some(k) => self.current = k,
                None => return false,
            }
        }
        self.clock += 1;
        self.entries[self.current].last_use = self.clock;
        true
    }

    /// Stores the factors of `key` as the current entry, dropping the least recently used entries
    /// beyond [`LU_CACHE_ENTRIES`] and [`LU_CACHE_MAX_NNZ`].
    pub fn insert(&mut self, key: K, lu: Lu) {
        self.make_room(lu.nnz(), 1, None);
        self.clock += 1;
        self.size += lu.nnz();
        self.current = self.entries.len();
        self.entries.push(Entry {
            key,
            lu,
            map: None,
            uses: 0,
            last_use: self.clock,
        });
    }

    /// Drops the least recently used entries, `keep` excepted, until `size` more values and `entries`
    /// more entries fit.
    fn make_room(&mut self, size: usize, entries: usize, keep: Option<u64>) {
        while self.entries.len() + entries > LU_CACHE_ENTRIES
            || (!self.entries.is_empty() && self.size + size > LU_CACHE_MAX_NNZ)
        {
            let oldest = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| Some(e.last_use) != keep)
                .min_by_key(|(_, e)| e.last_use);
            let Some((k, _)) = oldest else {
                break;
            };
            self.size -= self.entries[k].size();
            self.entries.swap_remove(k);
        }
    }

    /// The entry of the last [`Self::lookup`] or [`Self::insert`].
    pub fn current(&mut self) -> Option<&mut Entry<K>> {
        self.entries.get_mut(self.current)
    }

    /// Gives the current entry its map.
    pub fn set_map(&mut self, map: LinearMap) {
        let Some(used) = self.entries.get(self.current).map(|e| e.last_use) else {
            return;
        };
        self.make_room(map.size(), 0, Some(used));
        self.size += map.size();
        self.current = self
            .entries
            .iter()
            .position(|e| e.last_use == used)
            .unwrap_or(0);
        self.entries[self.current].map = Some(map);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lu(v: f64) -> Lu {
        Lu::factor_dense(vec![v], 1).unwrap()
    }

    #[test]
    fn the_cache_keeps_the_most_recently_used_factors() {
        let mut cache: FactorCache<usize> = FactorCache::default();
        for k in 0..LU_CACHE_ENTRIES + 6 {
            assert!(!cache.lookup(|&key| key == k));
            cache.insert(k, lu(k as f64 + 1.0));
            // Key 0 is used again on every insert, so it is never the least recently used.
            assert!(cache.lookup(|&key| key == 0));
        }
        assert_eq!(cache.entries.len(), LU_CACHE_ENTRIES);
        assert_eq!(cache.size, LU_CACHE_ENTRIES);
        // The current entry solves with its own factors: 1·x = 1 for key 0.
        let x = cache.current().unwrap().lu.solve(&[1.0]).unwrap();
        assert_eq!(x, vec![1.0]);
        // Keys 1 … 6 were evicted (least recently used), 7 and later are kept.
        assert!((1..=6).all(|k| !cache.lookup(|&key| key == k)));
        assert!(cache.lookup(|&key| key == 7));
        let x = cache.current().unwrap().lu.solve(&[8.0]).unwrap();
        assert_eq!(x, vec![1.0]);
    }

    /// A map that needs the place of older entries drops them and stays with its own entry.
    #[test]
    fn a_large_map_drops_the_oldest_entries() {
        let mut cache: FactorCache<usize> = FactorCache::default();
        for k in 0..3 {
            cache.insert(k, lu(1.0));
        }
        assert!(cache.lookup(|&key| key == 1));
        let map = LinearMap::build(LU_CACHE_MAX_NNZ - 2, 1, |_, c| {
            c.fill(1.0);
            Ok(())
        });
        cache.set_map(map.unwrap());
        assert!(cache.current().unwrap().map.is_some());
        assert_eq!(cache.current().unwrap().key, 1);
        assert_eq!(cache.entries.len(), 2);
        assert!(!cache.lookup(|&key| key == 0));
        assert_eq!(cache.size, LU_CACHE_MAX_NNZ);
    }

    /// P·u for every number of columns around the blocks of four, with a column of zeros.
    #[test]
    fn a_map_is_the_matrix_vector_product() {
        for inputs in 1..11 {
            let rows = 5;
            let p = |i: usize, k: usize| {
                if k == 2 {
                    0.0
                } else {
                    (i * 7 + k * k) as f64 - 3.5
                }
            };
            let map = LinearMap::build(rows, inputs, |k, c| {
                c.iter_mut().enumerate().for_each(|(i, v)| *v = p(i, k));
                Ok(())
            })
            .unwrap();
            let u: Vec<f64> = (0..inputs).map(|k| 0.5 * k as f64 - 1.0).collect();
            let mut out = vec![9.0; rows];
            map.apply(&u, &mut out);
            for (i, o) in out.iter().enumerate() {
                // Small multiples of 1/4: exact in every order of the sum.
                let want: f64 = (0..inputs).map(|k| p(i, k) * u[k]).sum();
                assert_eq!(*o, want, "{inputs} inputs, row {i}");
            }
        }
    }

    #[test]
    fn build_rows_apply_into_and_edge_cases() {
        // Subset active_rows scatter into a larger output slice.
        let subset = vec![1, 4];
        let map = LinearMap::build_rows(Some(subset.clone()), 6, 3, |k, c| {
            c[0] = (k + 1) as f64;
            c[1] = -(k as f64);
            Ok(())
        })
        .unwrap();
        let mut buf = Vec::new();
        let mut out = vec![42.0; 6];
        assert!(map.apply_into(&[2.0, 3.0, 5.0], &mut buf, &mut out));
        assert_eq!(out[1], 1.0 * 2.0 + 2.0 * 3.0 + 3.0 * 5.0);
        assert_eq!(out[4], 0.0 * 2.0 - 1.0 * 3.0 - 2.0 * 5.0);
        // Untouched rows retain previous values.
        assert_eq!(out[0], 42.0);
        assert_eq!(out[5], 42.0);
        // Non-finite input produces false.
        assert!(!map.apply_into(&[f64::NAN, 1.0, 1.0], &mut buf, &mut out));

        // All-zero columns (empty `inputs`) zeroes `out` without panicking.
        let zero = LinearMap::build(4, 3, |_, c| {
            c.fill(0.0);
            Ok(())
        })
        .unwrap();
        let mut zout = vec![7.0; 4];
        assert!(zero.apply_into(&[1.0, 2.0, 3.0], &mut buf, &mut zout));
        assert_eq!(zout, vec![0.0; 4]);

        // Zero active rows does not panic in `apply` or `apply_into`.
        let empty = LinearMap::build_rows(Some(Vec::new()), 4, 2, |_, _| Ok(())).unwrap();
        let mut eout = vec![3.0; 4];
        assert!(empty.apply_into(&[1.0, 2.0], &mut buf, &mut eout));
        assert_eq!(eout, vec![3.0; 4]);
    }
}
