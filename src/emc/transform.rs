//! Spectrum of a long piecewise-linear signal: hundreds of thousands of harmonics of a signal with
//! as many corners.
//!
//! [`super::harmonics`] adds every corner to every harmonic, which takes too long for the output
//! period of an inverter (50 Hz to 30 MHz: 600 000 harmonics). The sums are the same here,
//!
//! ```text
//! c_k = (1/T)·[ j/ω_k · Σ_p a_p·e^(−jω_k·t_p) + 1/ω_k² · Σ_p b_p·e^(−jω_k·t_p) ],  ω_k = 2πk/T
//! ```
//!
//! with the jumps a_p and the changes of slope b_p at the corners t_p, but the two sums come from a
//! fast Fourier transform of a [`Train`]: every corner is spread over the [`WIDTH`] nearest points of
//! a grid with the kernel φ(z) = exp(β·(√(1 − z²) − 1)), and the transform is divided by that of the
//! kernel (A. H. Barnett, J. Magland, L. af Klinteberg, "A parallel nonuniform fast Fourier
//! transform library based on an 'exponential of semicircle' kernel", SIAM J. Sci. Comput. 41(5),
//! 2019). With this width the error is some 1e-12 of the sum of the magnitudes.

use std::f64::consts::PI;

use crate::circuit::ac::Complex;

/// Points of the grid over which one corner is spread (count).
const WIDTH: usize = 16;

/// Smallest ratio of the grid to twice the number of harmonics (1).
const OVERSAMPLING: f64 = 1.5;

/// Nodes of the quadrature for the transform of the kernel on one half of it (count).
const KERNEL_NODES: usize = 64;

/// Fast Fourier transform of a power of two of points (J. W. Cooley, J. W. Tukey, Math. Comp. 19,
/// 1965), z_k = Σ_j x_j·e^(∓2πjk/n).
pub(super) struct Fft {
    n: usize,
    /// e^(−2πjk/n) for k < n/2.
    twiddles: Vec<Complex>,
}

impl Fft {
    /// For `n` points, a power of two.
    pub fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let twiddles = (0..n / 2)
            .map(|k| {
                let (s, c) = (2.0 * PI * k as f64 / n as f64).sin_cos();
                Complex::new(c, -s)
            })
            .collect();
        Self { n, twiddles }
    }

    /// Number of points (count).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Transforms `x` in place, with e^(−j…).
    pub fn forward(&self, x: &mut [Complex]) {
        let n = self.n;
        if n < 2 {
            return;
        }
        let shift = usize::BITS - n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> shift;
            if i < j {
                x.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let step = n / (2 * half);
            for block in x.chunks_exact_mut(2 * half) {
                let (a, b) = block.split_at_mut(half);
                let w = self.twiddles.iter().step_by(step);
                for ((a, b), w) in a.iter_mut().zip(b).zip(w) {
                    let u = *b * *w;
                    *b = *a - u;
                    *a = *a + u;
                }
            }
            half *= 2;
        }
    }
}

/// Grid and kernel for the harmonics 1 to `n` of a period.
pub(crate) struct TrainPlan {
    /// Period in s.
    period: f64,
    /// Number of harmonics (count).
    n: usize,
    fft: Fft,
    beta: f64,
    /// 1/φ̂ at the harmonics 1 to n.
    correction: Vec<f64>,
}

impl TrainPlan {
    /// Points of the transform of one train for `n` harmonics (count), 16 bytes each.
    pub fn size(n: usize) -> usize {
        let size = (2.0 * OVERSAMPLING * (n + 1) as f64) as usize;
        size.max(2 * WIDTH).next_power_of_two()
    }

    /// For the harmonics 1 to `n` (≥ 1) of `period` in s (> 0).
    pub fn new(period: f64, n: usize) -> Self {
        let size = Self::size(n);
        let sigma = size as f64 / (2.0 * (n + 1) as f64);
        let beta = 0.97 * PI * WIDTH as f64 * (1.0 - 0.5 / sigma);
        // φ̂(k) = Σ_x φ(2x/w)·cos(2πkx/size) by the trapezoidal rule, which converges geometrically:
        // the kernel and its derivatives are e^(−β) at the ends.
        let h = 0.5 * WIDTH as f64 / KERNEL_NODES as f64;
        let nodes: Vec<(f64, f64)> = (0..KERNEL_NODES)
            .map(|i| {
                let weight = if i == 0 { h } else { 2.0 * h };
                let z = i as f64 / KERNEL_NODES as f64;
                (i as f64 * h, weight * kernel(beta, z))
            })
            .collect();
        let correction = (1..=n)
            .map(|k| {
                // cos(i·x) by the recurrence cos((i+1)x) = 2·cos(x)·cos(ix) − cos((i−1)x).
                let c = (2.0 * PI * k as f64 * h / size as f64).cos();
                let (mut before, mut now) = (c, 1.0);
                let mut sum = 0.0;
                for (_, weight) in &nodes {
                    sum += weight * now;
                    (before, now) = (now, 2.0 * c * now - before);
                }
                1.0 / sum
            })
            .collect();
        Self {
            period,
            n,
            fft: Fft::new(size),
            beta,
            correction,
        }
    }

    /// Period in s.
    pub fn period(&self) -> f64 {
        self.period
    }

    /// Angular frequency of harmonic 1 in rad/s.
    fn w_1(&self) -> f64 {
        2.0 * PI / self.period
    }

    /// A train without pulses.
    fn train(&self) -> Train {
        Train {
            grid: vec![0.0; self.fft.n],
        }
    }

    /// Adds a pulse of the weight `y` at the time `t` in s from the start of the period.
    fn add(&self, train: &mut Train, t: f64, y: f64) {
        if y == 0.0 {
            return;
        }
        let size = self.fft.n;
        let x = (t / self.period).rem_euclid(1.0) * size as f64;
        let half = 0.5 * WIDTH as f64;
        let first = (x - half).ceil();
        for i in 0..WIDTH {
            let at = first + i as f64;
            let z = (at - x) / half;
            let j = (at as i64).rem_euclid(size as i64) as usize;
            train.grid[j] += y * kernel(self.beta, z);
        }
    }

    /// Σ_p y_p·e^(−jω_k·t_p) of two trains for the harmonics 1 to n.
    fn transform(&self, a: &Train, b: &Train) -> [Vec<Complex>; 2] {
        let mut z: Vec<Complex> = a
            .grid
            .iter()
            .zip(&b.grid)
            .map(|(a, b)| Complex::new(*a, *b))
            .collect();
        self.fft.forward(&mut z);
        let mut out = [Vec::with_capacity(self.n), Vec::with_capacity(self.n)];
        // Both trains are real: A = (Z(k) + Z*(−k))/2, B = (Z(k) − Z*(−k))/(2j).
        for (k, c) in (1..=self.n).zip(&self.correction) {
            let (p, m) = (z[k], z[z.len() - k]);
            out[0].push(Complex::new(p.re + m.re, p.im - m.im) * (0.5 * c));
            out[1].push(Complex::new(p.im + m.im, m.re - p.re) * (0.5 * c));
        }
        out
    }

    /// [`Self::transform`] of one train.
    fn transform_one(&self, a: &Train) -> Vec<Complex> {
        let mut z: Vec<Complex> = a.grid.iter().map(|a| Complex::new(*a, 0.0)).collect();
        self.fft.forward(&mut z);
        let harmonics = z[1..].iter().zip(&self.correction);
        harmonics.map(|(z, c)| *z * *c).collect()
    }

    /// Phasors (peak, of a cosine) of the harmonics 1 to n from the transforms of the slope changes
    /// `kinks` (left − right, in units of the signal per s) and of the `jumps` (left − right).
    fn phasors(&self, kinks: &[Complex], jumps: Option<&[Complex]>) -> Vec<Complex> {
        let (w_1, scale) = (self.w_1(), 2.0 / self.period);
        (1..=self.n)
            .map(|k| {
                let w = k as f64 * w_1;
                let mut c = kinks[k - 1] * (1.0 / (w * w));
                if let Some(j) = jumps {
                    let j = j[k - 1] * (1.0 / w);
                    c = c + Complex::new(-j.im, j.re);
                }
                c * scale
            })
            .collect()
    }
}

/// Pulses of different weight in a period, spread over a grid.
struct Train {
    grid: Vec<f64>,
}

/// Corners of a piecewise-linear signal over the period, taken point by point.
pub(crate) struct Corners {
    kinks: Train,
    jumps: Option<Train>,
    last: Option<(f64, f64)>,
    first_slope: Option<f64>,
    slope: Option<f64>,
}

impl Corners {
    /// With `jumps`, a repeated time is a jump.
    pub fn new(plan: &TrainPlan, jumps: bool) -> Self {
        Self {
            kinks: plan.train(),
            jumps: jumps.then(|| plan.train()),
            last: None,
            first_slope: None,
            slope: None,
        }
    }

    /// Adds the value `y` at the time `t` in s from the start of the period.
    pub fn point(&mut self, plan: &TrainPlan, t: f64, y: f64) {
        let Some((t_0, y_0)) = self.last.replace((t, y)) else {
            return;
        };
        let dt = t - t_0;
        if dt <= 0.0 {
            match &mut self.jumps {
                Some(j) => plan.add(j, t, y_0 - y),
                // Without jumps a repeated time is the same point.
                None => self.last = Some((t_0, y_0)),
            }
            return;
        }
        let s = (y - y_0) / dt;
        if let Some(before) = self.slope.replace(s) {
            plan.add(&mut self.kinks, t_0, before - s);
        }
        self.first_slope.get_or_insert(s);
    }

    /// Phasors (peak, of a cosine) of the harmonics 1 to n, as [`super::harmonics`]. The points must
    /// span the period; a gap between its end and its start is taken out as a straight line.
    ///
    /// The error of the transform is constant over the frequency and the slopes count with 1/ω², so the
    /// lowest harmonics are the least accurate ones.
    pub fn phasors(mut self, plan: &TrainPlan) -> Vec<Complex> {
        if let (Some(first), Some(last)) = (self.first_slope, self.slope) {
            plan.add(&mut self.kinks, 0.0, last - first);
        }
        match &self.jumps {
            Some(j) => {
                let [kinks, jumps] = plan.transform(&self.kinks, j);
                plan.phasors(&kinks, Some(&jumps))
            }
            None => plan.phasors(&plan.transform_one(&self.kinks), None),
        }
    }
}

/// φ(z), 0 outside −1 … 1.
fn kernel(beta: f64, z: f64) -> f64 {
    let r = 1.0 - z * z;
    if r > 0.0 {
        (beta * (r.sqrt() - 1.0)).exp()
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emc::harmonics;

    #[test]
    fn transform_of_a_few_points_by_definition() {
        let x: Vec<Complex> = (0..16)
            .map(|k| Complex::new((k * k % 7) as f64, (k % 5) as f64 - 1.0))
            .collect();
        let mut z = x.clone();
        Fft::new(16).forward(&mut z);
        for (k, z) in z.iter().enumerate() {
            let want = x.iter().enumerate().fold(Complex::ZERO, |s, (j, x)| {
                let (im, re) = (-2.0 * PI * (j * k) as f64 / 16.0).sin_cos();
                s + *x * Complex::new(re, im)
            });
            assert!((*z - want).abs() < 1e-12);
        }
    }

    /// An uneven signal with jumps against the exact sums of [`harmonics`].
    #[test]
    fn long_signal_equals_the_exact_sums() {
        let period = 3e-3;
        let mut x = 0.37;
        let mut random = || {
            x = 3.99 * x * (1.0 - x);
            x
        };
        let (mut t, mut y) = (vec![2.0], vec![1.0]);
        let corners = 400;
        for k in 1..corners {
            let at = 2.0 + period * (k as f64 + 0.8 * random()) / corners as f64;
            t.push(at);
            y.push(400.0 * random());
            if k % 7 == 0 {
                t.push(at);
                y.push(-400.0 * random());
            }
        }
        t.push(2.0 + period);
        y.push(1.0);
        let slopes: Vec<f64> = (1..t.len())
            .filter(|&k| t[k] > t[k - 1])
            .map(|k| (y[k] - y[k - 1]) / (t[k] - t[k - 1]))
            .collect();
        let kinks: f64 = slopes.windows(2).map(|s| (s[1] - s[0]).abs()).sum();
        for n in [40, 3000, 20_000] {
            let want = harmonics(&t, &y, n).unwrap();
            let plan = TrainPlan::new(period, n);
            let mut corners = Corners::new(&plan, true);
            for (t, y) in t.iter().zip(&y) {
                corners.point(&plan, t - 2.0, *y);
            }
            let got = corners.phasors(&plan);
            for (k, z) in got.iter().enumerate() {
                let (s, c) = want.phase[k].sin_cos();
                let want = Complex::new(c, s) * (2f64.sqrt() * want.rms[k]);
                let w = 2.0 * PI * (k + 1) as f64 / period;
                // The transform, and the rounding of the instants, whose phase grows with k.
                let part = 1e-11 + 1e-12 * k as f64;
                let tol = 1e-9 + part * kinks * 2.0 / (period * w * w);
                assert!((*z - want).abs() < tol, "{n} {k}: {z:?} {want:?} {tol}");
            }
        }
    }
}
