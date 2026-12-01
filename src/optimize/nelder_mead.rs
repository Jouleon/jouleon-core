//! Nelder–Mead simplex search with box bounds.
//!
//! Lagarias, Reeds, Wright & Wright, "Convergence properties of the Nelder–Mead simplex method
//! in low dimensions", SIAM J. Optim. 9 (1998) 112–147: reflection 1, expansion 2,
//! contraction ½, shrink ½. Coordinates are scaled to the unit box u ∈ [0, 1]ⁿ
//! (x = lower + u·(upper − lower)) and every trial point is projected onto the box
//! (clamping), which keeps all evaluations inside the bounds and lets the simplex settle on a
//! face when the minimum lies on the boundary. Because projection can flatten the simplex,
//! the search restarts from the best vertex with a fresh simplex until a restart no longer
//! lowers the merit (a common remedy, e.g. Kelley, Iterative Methods for Optimization, 1999,
//! §8.1.3).

use super::Halt;

/// Edge length of the start simplex in unit-box coordinates (dimensionless).
const START_STEP: f64 = 0.1;
/// Maximum number of restarts after the first run (count).
const MAX_RESTARTS: usize = 20;

/// Minimises `f` (taking x in the parameters' units) over the box [lower, upper] from
/// `start`. `x_tol` is the vertex spread, relative to each box width, at which one run stops.
/// Returns `Ok(true)` when the last run met the tolerance.
pub(crate) fn minimize_box(
    lower: &[f64],
    upper: &[f64],
    start: &[f64],
    x_tol: f64,
    f: &mut dyn FnMut(&[f64]) -> Result<f64, Halt>,
) -> Result<bool, Halt> {
    let n = lower.len();
    let width: Vec<f64> = (0..n).map(|i| upper[i] - lower[i]).collect();
    let to_x = |u: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| (lower[i] + u[i] * width[i]).clamp(lower[i], upper[i]))
            .collect()
    };
    let mut eval = |u: &[f64]| f(&to_x(u));

    let mut best_u: Vec<f64> = (0..n)
        .map(|i| {
            if width[i] > 0.0 {
                ((start[i] - lower[i]) / width[i]).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let mut best_f = eval(&best_u)?;
    let mut converged = false;
    for _ in 0..=MAX_RESTARTS {
        let (u, fu, ok) = run(&best_u, best_f, x_tol, &mut eval)?;
        converged = ok;
        // NaN never occurs: merits are finite or +inf.
        let improved = fu < best_f;
        if improved {
            best_u = u;
            best_f = fu;
        } else {
            break;
        }
    }
    Ok(converged)
}

/// Projects a point onto the unit box.
fn project(u: &mut [f64]) {
    for v in u.iter_mut() {
        *v = v.clamp(0.0, 1.0);
    }
}

/// `a + t·(b − a)`, projected onto the unit box.
fn affine(a: &[f64], b: &[f64], t: f64) -> Vec<f64> {
    let mut p: Vec<f64> = a.iter().zip(b).map(|(&a, &b)| a + t * (b - a)).collect();
    project(&mut p);
    p
}

/// One Nelder–Mead run from vertex `u0` (merit `f0`). Returns the best vertex, its merit and
/// whether the size tolerance was met.
fn run(
    u0: &[f64],
    f0: f64,
    x_tol: f64,
    eval: &mut dyn FnMut(&[f64]) -> Result<f64, Halt>,
) -> Result<(Vec<f64>, f64, bool), Halt> {
    let n = u0.len();
    let mut simplex: Vec<(Vec<f64>, f64)> = Vec::with_capacity(n + 1);
    simplex.push((u0.to_vec(), f0));
    for i in 0..n {
        let mut v = u0.to_vec();
        // Step inwards when the start sits on (or near) the upper face.
        v[i] += if v[i] + START_STEP <= 1.0 {
            START_STEP
        } else {
            -START_STEP
        };
        let fv = eval(&v)?;
        simplex.push((v, fv));
    }
    loop {
        // Stable sort: ties keep their previous order (deterministic).
        simplex.sort_by(|a, b| a.1.total_cmp(&b.1));
        let size = simplex[1..]
            .iter()
            .flat_map(|(v, _)| v.iter().zip(&simplex[0].0).map(|(a, b)| (a - b).abs()))
            .fold(0.0, f64::max);
        if size <= x_tol {
            let (u, f) = simplex.swap_remove(0);
            return Ok((u, f, true));
        }
        let f_best = simplex[0].1;
        let f_second_worst = simplex[n - 1].1;
        let f_worst = simplex[n].1;
        let mut centroid = vec![0.0; n];
        for (v, _) in &simplex[..n] {
            for (c, x) in centroid.iter_mut().zip(v) {
                *c += x / n as f64;
            }
        }
        let worst = simplex[n].0.clone();
        let xr = affine(&centroid, &worst, -1.0);
        let fr = eval(&xr)?;
        if f_best <= fr && fr < f_second_worst {
            simplex[n] = (xr, fr);
            continue;
        }
        if fr < f_best {
            let xe = affine(&centroid, &worst, -2.0);
            let fe = eval(&xe)?;
            simplex[n] = if fe < fr { (xe, fe) } else { (xr, fr) };
            continue;
        }
        if fr < f_worst {
            // Outside contraction.
            let xc = affine(&centroid, &xr, 0.5);
            let fc = eval(&xc)?;
            if fc <= fr {
                simplex[n] = (xc, fc);
                continue;
            }
        } else {
            // Inside contraction.
            let xcc = affine(&centroid, &worst, 0.5);
            let fcc = eval(&xcc)?;
            if fcc < f_worst {
                simplex[n] = (xcc, fcc);
                continue;
            }
        }
        // Shrink towards the best vertex.
        let best = simplex[0].0.clone();
        for vertex in simplex.iter_mut().skip(1) {
            let v = affine(&best, &vertex.0, 0.5);
            let fv = eval(&v)?;
            *vertex = (v, fv);
        }
    }
}
