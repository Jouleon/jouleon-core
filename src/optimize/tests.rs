//! Verification tests of the optimiser against closed-form optima and hand-computed sets.

use super::*;

fn cont() -> impl FnMut(OptimizeProgress) -> Control {
    |_| Control::Continue
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// Acceptance 1: f(x) = a·x + b/x on x > 0 has f'(x) = a − b/x² = 0 at x* = √(b/a) (closed
/// form). Golden section and Brent must hit it to 1e-8 relative. The limit of any
/// comparison-based search is about √(2ε) ≈ 2e-8 relative for a smooth minimum (worst-case
/// rounding noise of f); the actual rounding of this two-term f is smaller, so 1e-8 holds.
#[test]
fn scalar_methods_find_closed_form_minimum() {
    for &(a, b, lo, hi) in &[
        (2.0_f64, 8.0_f64, 0.1, 10.0),
        (1.0, 3.0, 0.01, 100.0),
        (5e-3, 7.0, 1.0, 1e3),
        (3.7, 0.11, 1e-3, 2.0),
    ] {
        let x_star = (b / a).sqrt();
        let mut evals = Vec::new();
        for method in [ScalarMethod::GoldenSection, ScalarMethod::Brent] {
            let opts = OptimizeOptions {
                scalar_method: method,
                ..Default::default()
            };
            let r = minimize(
                &[Parameter::continuous("x", lo, hi)],
                &mut |x| Ok(Evaluation::objective(a * x[0] + b / x[0])),
                &opts,
                &mut cont(),
            )
            .unwrap();
            assert!(r.converged);
            assert!(
                rel(r.x[0], x_star) < 1e-8,
                "{method:?} a={a} b={b}: x = {} vs x* = {x_star}",
                r.x[0]
            );
            // f(x*) = 2·√(ab).
            assert!(rel(r.merit, 2.0 * (a * b).sqrt()) < 1e-14);
            evals.push(r.evaluations);
        }
        // Brent's parabolic steps converge superlinearly: fewer evaluations than golden section.
        assert!(evals[1] < evals[0], "evaluations golden/brent = {evals:?}");
    }
}

/// Scalar minimum on the boundary: f = x on [2, 5] has its minimum at the lower bound.
#[test]
fn scalar_minimum_on_bound() {
    for method in [ScalarMethod::GoldenSection, ScalarMethod::Brent] {
        let opts = OptimizeOptions {
            scalar_method: method,
            ..Default::default()
        };
        let r = minimize(
            &[Parameter::continuous("x", 2.0, 5.0)],
            &mut |x| Ok(Evaluation::objective(x[0])),
            &opts,
            &mut cont(),
        )
        .unwrap();
        assert!((r.x[0] - 2.0).abs() < 1e-9, "{method:?}: {}", r.x[0]);
        assert!(r.history.iter().all(|h| (2.0..=5.0).contains(&h.x[0])));
    }
}

fn rosenbrock(x: &[f64]) -> Result<Evaluation> {
    let (u, v) = (x[0], x[1]);
    Ok(Evaluation::objective(
        (1.0 - u).powi(2) + 100.0 * (v - u * u).powi(2),
    ))
}

/// Acceptance 2a: Rosenbrock f = (1 − x)² + 100·(y − x²)² has its only minimum f = 0 at (1, 1).
#[test]
fn nelder_mead_rosenbrock() {
    let mut px = Parameter::continuous("x", -2.0, 2.0);
    px.initial = Some(-1.2);
    let mut py = Parameter::continuous("y", -2.0, 2.0);
    py.initial = Some(1.0);
    let r = minimize(
        &[px, py],
        &mut rosenbrock,
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    assert!(r.converged);
    assert!((r.x[0] - 1.0).abs() < 1e-6, "x = {:?}", r.x);
    assert!((r.x[1] - 1.0).abs() < 1e-6, "x = {:?}", r.x);
    assert!(r.merit < 1e-12);
}

/// Acceptance 2b: Rosenbrock on the box x ∈ [−2, 0.5], y ∈ [−2, 2]. For fixed x the term
/// 100·(y − x²)² vanishes at y = x², leaving (1 − x)², which falls up to x = 1; so the
/// constrained minimum is on the face x = 0.5 at (0.5, 0.25) with f = 0.25 (by hand). No
/// evaluation may leave the box.
#[test]
fn nelder_mead_respects_bounds() {
    let r = minimize(
        &[
            Parameter::continuous("x", -2.0, 0.5),
            Parameter::continuous("y", -2.0, 2.0),
        ],
        &mut rosenbrock,
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    assert!((r.x[0] - 0.5).abs() < 1e-7, "x = {:?}", r.x);
    assert!((r.x[1] - 0.25).abs() < 1e-6, "x = {:?}", r.x);
    assert!((r.merit - 0.25).abs() < 1e-10);
    for h in &r.history {
        assert!((-2.0..=0.5).contains(&h.x[0]) && (-2.0..=2.0).contains(&h.x[1]));
    }

    // Separable bowl with its centre (3, −3, 2, 9) outside the box [0, 1]⁴: the box minimum is
    // the projection of the centre, (1, 0, 1, 1), f = 4 + 9 + 1 + 64 = 78 (by hand).
    let c = [3.0, -3.0, 2.0, 9.0];
    let params: Vec<Parameter> = (0..4)
        .map(|i| Parameter::continuous(&format!("p{i}"), 0.0, 1.0))
        .collect();
    let r = minimize(
        &params,
        &mut |x| {
            Ok(Evaluation::objective(
                x.iter().zip(&c).map(|(a, b)| (a - b).powi(2)).sum(),
            ))
        },
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    for (got, want) in r.x.iter().zip([1.0, 0.0, 1.0, 1.0]) {
        assert!((got - want).abs() < 1e-8, "x = {:?}", r.x);
    }
    assert!((r.merit - 78.0).abs() < 1e-7);
}

/// Acceptance 3: Pareto front of a hand-computed set (both objectives minimised).
#[test]
fn pareto_front_matches_hand_set() {
    let pts = [
        (1.0, 9.0),      // 0: front (smallest a)
        (2.0, 7.0),      // 1: front
        (3.0, 8.0),      // 2: dominated by 1
        (3.0, 4.0),      // 3: front
        (4.0, 4.0),      // 4: dominated by 3 (equal b, larger a)
        (5.0, 2.0),      // 5: front
        (6.0, 2.0),      // 6: dominated by 5
        (7.0, 1.0),      // 7: front
        (8.0, 5.0),      // 8: dominated
        (3.0, 4.0),      // 9: duplicate of 3, kept
        (f64::NAN, 0.0), // 10: ignored
        (1.0, 9.5),      // 11: dominated by 0 (equal a, larger b)
    ];
    assert_eq!(pareto_front(&pts), vec![0, 1, 3, 9, 5, 7]);
    assert!(pareto_front(&[]).is_empty());
}

/// Pareto front through a grid sweep: f_a = x, f_b = (x − 3)² + y on the grid x ∈ {0..4},
/// y ∈ {0, 1}; point index = 2·i_x + i_y. The point (2, 0) fails and both x = 1 points violate
/// their constraint, so the candidates (f_a, f_b) are, by hand: #0 (0, 9), #1 (0, 10),
/// #5 (2, 2), #6 (3, 0), #7 (3, 1), #8 (4, 1), #9 (4, 2). #1 is dominated by #0, #7–#9 by #6;
/// #5 survives because its y = 0 twin failed. Front: #0, #5, #6.
#[test]
fn sweep_pareto_with_failures_and_constraints() {
    let axes = [
        SweepAxis::new("x", 0.0, 4.0, 5, Spacing::Linear),
        SweepAxis::new("y", 0.0, 1.0, 2, Spacing::Linear),
    ];
    let mut seen = 0;
    let r = grid_sweep(
        &axes,
        &mut |x| {
            if x[0] == 2.0 && x[1] == 0.0 {
                return Err(Error::NoConvergence { iterations: 7 });
            }
            Ok(Evaluation {
                objectives: vec![x[0], (x[0] - 3.0).powi(2) + x[1]],
                constraints: vec![if x[0] == 1.0 { 0.5 } else { -1.0 }],
            })
        },
        &mut |p| {
            seen = p.evaluations;
            assert_eq!(p.total, Some(10));
            Control::Continue
        },
    )
    .unwrap();
    assert_eq!(seen, 10);
    assert_eq!(r.points.len(), 10);
    assert_eq!(r.failed(), 1);
    // Row-major, last axis fastest: index = 2·i_x + i_y.
    assert_eq!(r.points[4].x, vec![2.0, 0.0]);
    assert!(r.points[4]
        .error
        .as_deref()
        .unwrap()
        .contains("7 iterations"));
    assert!(!r.points[2].feasible);
    assert!(!r.points[3].feasible);
    assert_eq!(r.pareto_front(0, 1), vec![0, 5, 6]);
}

#[test]
fn sweep_axis_values() {
    let v = SweepAxis::new("f_sw", 1e4, 1e6, 3, Spacing::Log)
        .values()
        .unwrap();
    assert_eq!(v[0], 1e4);
    assert!(rel(v[1], 1e5) < 1e-14);
    assert_eq!(v[2], 1e6);
    let mut n = SweepAxis::new("n", 1.0, 4.0, 7, Spacing::Linear);
    n.integer = true;
    assert_eq!(n.values().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    assert!(SweepAxis::new("x", 0.0, 1.0, 3, Spacing::Log)
        .values()
        .is_err());
    assert!(grid_sweep(&[], &mut |_| Ok(Evaluation::default()), &mut cont()).is_err());
    let four: Vec<SweepAxis> = (0..4)
        .map(|_| SweepAxis::new("x", 0.0, 1.0, 2, Spacing::Linear))
        .collect();
    assert!(grid_sweep(&four, &mut |_| Ok(Evaluation::default()), &mut cont()).is_err());
}

/// 3×2 grid in row-major order (last axis fastest): by hand the points are
/// (1,10) (1,20) (2,10) (2,20) (3,10) (3,20), and f = 10·a + b gives 20, 30, 30, 40, 40, 50.
/// `grid_sweep` over linear axes and `grid_sweep_values` over the same explicit lists give
/// identical results.
#[test]
fn sweep_grid_3x2_row_major_order_and_values() {
    let lists = vec![vec![1.0, 2.0, 3.0], vec![10.0, 20.0]];
    let mut f = |x: &[f64]| Ok(Evaluation::objective(10.0 * x[0] + x[1]));
    let r = grid_sweep_values(&lists, &mut f, &mut cont()).unwrap();
    assert_eq!(r.axis_values, lists);
    let xs: Vec<Vec<f64>> = r.points.iter().map(|p| p.x.clone()).collect();
    assert_eq!(
        xs,
        vec![
            vec![1.0, 10.0],
            vec![1.0, 20.0],
            vec![2.0, 10.0],
            vec![2.0, 20.0],
            vec![3.0, 10.0],
            vec![3.0, 20.0],
        ]
    );
    let ys: Vec<f64> = r
        .points
        .iter()
        .map(|p| p.evaluation.as_ref().unwrap().objectives[0])
        .collect();
    assert_eq!(ys, vec![20.0, 30.0, 30.0, 40.0, 40.0, 50.0]);
    let axes = [
        SweepAxis::new("a", 1.0, 3.0, 3, Spacing::Linear),
        SweepAxis::new("b", 10.0, 20.0, 2, Spacing::Linear),
    ];
    assert_eq!(grid_sweep(&axes, &mut f, &mut cont()).unwrap(), r);
}

/// An explicit-values axis runs in the given order, unsorted and with repeats; empty axes,
/// non-finite values and more than 3 axes are rejected.
#[test]
fn sweep_explicit_values_axis() {
    let mut seen = Vec::new();
    let r = grid_sweep_values(
        &[vec![5.0, -1.0, 5.0, 0.25]],
        &mut |x| {
            seen.push(x[0]);
            Ok(Evaluation::objective(x[0] * x[0]))
        },
        &mut cont(),
    )
    .unwrap();
    assert_eq!(seen, vec![5.0, -1.0, 5.0, 0.25]);
    assert_eq!(
        r.points[3].evaluation.as_ref().unwrap().objectives,
        vec![0.0625]
    );
    let ok = |_: &[f64]| Ok(Evaluation::default());
    assert!(grid_sweep_values(&[vec![]], &mut ok.clone(), &mut cont()).is_err());
    assert!(grid_sweep_values(&[vec![f64::NAN]], &mut ok.clone(), &mut cont()).is_err());
    assert!(grid_sweep_values(&[], &mut ok.clone(), &mut cont()).is_err());
    assert!(grid_sweep_values(&vec![vec![1.0]; 4], &mut ok.clone(), &mut cont()).is_err());
}

/// Acceptance 4 at core level: P(n) = I²·R/n + n·P_sw is minimised over real n at
/// n* = I·√(R/P_sw) (dP/dn = −I²R/n² + P_sw = 0). For I = 60 A, R = 5 mΩ, P_sw = 0.8 W:
/// n* = 4.743, so the integer optimum is 4 or 5; P(4) = 7.7 W, P(5) = 7.6 W (by hand) → 5.
#[test]
fn integer_enumeration_parallel_devices() {
    let (i, r_ds, p_sw): (f64, f64, f64) = (60.0, 5e-3, 0.8);
    let n_star = i * (r_ds / p_sw).sqrt();
    let p = |n: f64| i * i * r_ds / n + n * p_sw;
    let expected = if p(n_star.floor()) <= p(n_star.ceil()) {
        n_star.floor()
    } else {
        n_star.ceil()
    };
    assert_eq!(expected, 5.0);
    let r = minimize(
        &[Parameter::integer("n", 1, 40)],
        &mut |x| Ok(Evaluation::objective(p(x[0]))),
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    assert_eq!(r.x, vec![5.0]);
    assert_eq!(r.evaluations, 40);
    assert!((r.merit - 7.6).abs() < 1e-12);
}

/// Mixed integer + continuous: f = (n − 2.6)² + (x − n)² over n ∈ {0..5}, x ∈ [0, 10]. For each
/// n the best x is n, leaving (n − 2.6)², smallest at n = 3 → (3, 3), f = 0.16.
#[test]
fn mixed_integer_continuous() {
    let r = minimize(
        &[
            Parameter::integer("n", 0, 5),
            Parameter::continuous("x", 0.0, 10.0),
        ],
        &mut |x| {
            Ok(Evaluation::objective(
                (x[0] - 2.6).powi(2) + (x[1] - x[0]).powi(2),
            ))
        },
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    assert_eq!(r.x[0], 3.0);
    assert!((r.x[1] - 3.0).abs() < 1e-8);
    assert!((r.merit - 0.16).abs() < 1e-12);
}

/// Hard constraint x ≥ 1 (g = 1 − x ≤ 0) on f = x²: minimum at x = 1. Failed evaluations
/// (here every x < 0.5) are recorded and do not stop the search.
#[test]
fn constraints_reject_and_penalty_with_failures() {
    let mut obj = |x: &[f64]| {
        if x[0] < 0.5 {
            return Err(Error::InvalidParameter("model diverged".into()));
        }
        Ok(Evaluation {
            objectives: vec![x[0] * x[0]],
            constraints: vec![1.0 - x[0]],
        })
    };
    let params = [Parameter::continuous("x", -2.0, 3.0)];
    for method in [ScalarMethod::GoldenSection, ScalarMethod::Brent] {
        let opts = OptimizeOptions {
            scalar_method: method,
            ..Default::default()
        };
        let r = minimize(&params, &mut obj, &opts, &mut cont()).unwrap();
        assert!(r.feasible);
        assert!((r.x[0] - 1.0).abs() < 1e-8, "{method:?}: {}", r.x[0]);
        assert!(r.failed_evaluations > 0);
        assert_eq!(
            r.failed_evaluations,
            r.history.iter().filter(|h| h.error.is_some()).count()
        );
    }
    // Quadratic penalty w·(1 − x)² for x < 1: minimum of x² + w(1 − x)² at x = w/(1 + w)
    // (by hand), slightly infeasible.
    let w = 99.0;
    let opts = OptimizeOptions {
        constraint_mode: ConstraintMode::Penalty { weight: w },
        ..Default::default()
    };
    let r = minimize(&params, &mut obj, &opts, &mut cont()).unwrap();
    assert!(rel(r.x[0], w / (1.0 + w)) < 1e-8, "x = {}", r.x[0]);
    assert!(!r.feasible);
}

#[test]
fn all_failed_is_an_error_and_budget_stops() {
    let e = minimize(
        &[Parameter::continuous("x", 0.0, 1.0)],
        &mut |_| Ok(Evaluation::objective(f64::NAN)),
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap_err();
    assert!(matches!(e, Error::NoConvergence { .. }));

    let opts = OptimizeOptions {
        max_evaluations: 30,
        ..Default::default()
    };
    let r = minimize(
        &[
            Parameter::continuous("x", -2.0, 2.0),
            Parameter::continuous("y", -2.0, 2.0),
        ],
        &mut rosenbrock,
        &opts,
        &mut cont(),
    )
    .unwrap();
    assert!(!r.converged);
    assert_eq!(r.evaluations, 30);
}

#[test]
fn observer_cancels() {
    let mut calls = 0;
    let e = minimize(
        &[
            Parameter::continuous("x", -2.0, 2.0),
            Parameter::continuous("y", -2.0, 2.0),
        ],
        &mut rosenbrock,
        &OptimizeOptions::default(),
        &mut |p| {
            calls += 1;
            assert_eq!(p.evaluations, calls);
            if calls == 5 {
                Control::Stop
            } else {
                Control::Continue
            }
        },
    )
    .unwrap_err();
    assert_eq!(e, Error::Cancelled);
    assert_eq!(calls, 5);
    let e = grid_sweep(
        &[SweepAxis::new("x", 0.0, 1.0, 10, Spacing::Linear)],
        &mut |_| Ok(Evaluation::default()),
        &mut |_| Control::Stop,
    )
    .unwrap_err();
    assert_eq!(e, Error::Cancelled);
}

#[test]
fn deterministic_and_validated() {
    let params = [
        Parameter::continuous("x", -2.0, 2.0),
        Parameter::continuous("y", -2.0, 2.0),
    ];
    let a = minimize(
        &params,
        &mut rosenbrock,
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    let b = minimize(
        &params,
        &mut rosenbrock,
        &OptimizeOptions::default(),
        &mut cont(),
    )
    .unwrap();
    assert_eq!(a, b);

    let bad = |p: Vec<Parameter>, o: OptimizeOptions| {
        minimize(&p, &mut rosenbrock, &o, &mut cont()).is_err()
    };
    assert!(bad(vec![], OptimizeOptions::default()));
    assert!(bad(
        vec![Parameter::continuous("x", 1.0, 0.0)],
        OptimizeOptions::default()
    ));
    assert!(bad(
        (0..5)
            .map(|_| Parameter::continuous("x", 0.0, 1.0))
            .collect(),
        OptimizeOptions::default()
    ));
    assert!(bad(
        vec![Parameter::integer("n", 0, 1_000_000)],
        OptimizeOptions::default()
    ));
    let mut no_int = Parameter::integer("n", 0, 0);
    no_int.lower = 0.2;
    no_int.upper = 0.8;
    assert!(bad(vec![no_int], OptimizeOptions::default()));
    let p1 = vec![Parameter::continuous("x", 0.0, 1.0)];
    for o in [
        OptimizeOptions {
            x_tol: 0.0,
            ..Default::default()
        },
        OptimizeOptions {
            max_evaluations: 0,
            ..Default::default()
        },
        OptimizeOptions {
            constraint_mode: ConstraintMode::Penalty { weight: -1.0 },
            ..Default::default()
        },
    ] {
        assert!(bad(p1.clone(), o));
    }
}

/// Results go through the AI tools and FFI as JSON: the public types must be serde types.
#[test]
fn public_types_are_serde() {
    fn is_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
    is_serde::<OptimizeResult>();
    is_serde::<SweepResult>();
    is_serde::<OptimizeOptions>();
    is_serde::<Parameter>();
    is_serde::<SweepAxis>();
    is_serde::<OptimizeProgress>();
}
