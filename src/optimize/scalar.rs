//! One-dimensional bounded minimisation: golden section and Brent's method.

use super::Halt;

/// Inverse golden ratio squared, (3 − √5)/2 ≈ 0.381966 (Numerical Recipes 3rd ed., eq. 10.2.4).
const C_GOLD: f64 = 0.381_966_011_250_105_1;

/// Smallest usable bracket width for a bracket around `a`..`b` (a few ulps), so that the
/// searches terminate even for `tol` = 0.
fn tol_floor(a: f64, b: f64, tol: f64) -> f64 {
    tol.max(4.0 * f64::EPSILON * a.abs().max(b.abs()))
}

/// Golden-section search for a minimum of `f` on [a, b] (Kiefer 1953; Press et al., Numerical
/// Recipes 3rd ed., §10.2). Stops when the bracket is ≤ 2·tol. Returns `Ok(true)` when the
/// tolerance was met; the best point is tracked by the caller's evaluation records.
pub(crate) fn golden_section(
    a: f64,
    b: f64,
    tol: f64,
    f: &mut dyn FnMut(f64) -> Result<f64, Halt>,
) -> Result<bool, Halt> {
    let tol = tol_floor(a, b, tol);
    if b - a <= 2.0 * tol {
        f(0.5 * (a + b))?;
        return Ok(true);
    }
    let (mut a, mut b) = (a, b);
    let mut c = a + C_GOLD * (b - a);
    let mut d = b - C_GOLD * (b - a);
    let mut fc = f(c)?;
    let mut fd = f(d)?;
    while b - a > 2.0 * tol {
        // Ties keep the left part, so a failed (+inf) pair still shrinks deterministically.
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = a + C_GOLD * (b - a);
            fc = f(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = b - C_GOLD * (b - a);
            fd = f(d)?;
        }
    }
    Ok(true)
}

/// Brent's method for a minimum of `f` on [a, b]: golden section safeguarded parabolic
/// interpolation (Brent, Algorithms for Minimization without Derivatives, 1973, ch. 5;
/// Forsythe, Malcolm & Moler, Computer Methods for Mathematical Computations, 1977, `fmin`).
/// Steps are at least tol1 = tol/3 + 2ε|x|; stops when the bracket is about ≤ 4·tol1.
/// Non-finite values (failed points) force a golden-section step. Returns `Ok(true)` when the
/// tolerance was met.
pub(crate) fn brent(
    a: f64,
    b: f64,
    tol: f64,
    f: &mut dyn FnMut(f64) -> Result<f64, Halt>,
) -> Result<bool, Halt> {
    let tol = tol_floor(a, b, tol);
    if b - a <= 2.0 * tol {
        f(0.5 * (a + b))?;
        return Ok(true);
    }
    let (mut a, mut b) = (a, b);
    let mut x = a + C_GOLD * (b - a);
    let (mut v, mut w) = (x, x);
    let mut fx = f(x)?;
    let (mut fv, mut fw) = (fx, fx);
    let mut d: f64 = 0.0;
    let mut e: f64 = 0.0;
    loop {
        let xm = 0.5 * (a + b);
        let tol1 = tol / 3.0 + 2.0 * f64::EPSILON * x.abs();
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok(true);
        }
        let mut golden = true;
        if e.abs() > tol1 && fx.is_finite() && fw.is_finite() && fv.is_finite() {
            // Parabola through (v, fv), (w, fw), (x, fx); vertex at x + p/q.
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let e_old = e;
            if p.abs() < (0.5 * q * e_old).abs() && p > q * (a - x) && p < q * (b - x) {
                e = d;
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                golden = false;
            }
        }
        if golden {
            e = if x < xm { b - x } else { a - x };
            d = C_GOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = f(u)?;
        if fu <= fx {
            if u < x {
                b = x;
            } else {
                a = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
}
