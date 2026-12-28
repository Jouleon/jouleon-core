//! Radiated emission (`emc::radiated`) against closed forms and an independent calculation with
//! potentials (jouleon/jouleon#453).

use std::f64::consts::PI;

use jouleon_core::circuit::ac::Complex;
use jouleon_core::emc::radiated::*;
use jouleon_core::emc::{LimitLine, LimitPoint};

const J: Complex = Complex::new(0.0, 1.0);
const DISTANCES: [f64; 3] = [1.0, 3.0, 10.0];
const FREQUENCIES: [f64; 5] = [30e6, 50e6, 75e6, 150e6, 300e6];

fn close(a: Complex, b: Complex, tol: f64) -> bool {
    (a - b).abs() <= tol * b.abs().max(a.abs())
}

fn db(ratio: f64) -> f64 {
    20.0 * ratio.log10()
}

/// 1/(jkr).
fn near(k: f64, r: f64) -> Complex {
    (J * (k * r)).recip()
}

fn wave(k: f64, r: f64) -> Complex {
    Complex::new((k * r).cos(), -(k * r).sin())
}

/// Balanis, *Antenna Theory*, eq. 4-8a and 4-10a/b in spherical coordinates: element along z.
#[test]
fn short_element_in_spherical_coordinates() {
    let dl = 0.01;
    for f in FREQUENCIES {
        let k = 2.0 * PI * f / C_0;
        for r in DISTANCES {
            for theta in [0.2f64, 1.0, PI / 2.0, 2.5] {
                let (s, c) = theta.sin_cos();
                let n = near(k, r);
                let e_r = (Complex::ONE + n) * wave(k, r) * (ETA_0 * dl * c / (2.0 * PI * r * r));
                let e_t = J
                    * (Complex::ONE + n + n * n)
                    * wave(k, r)
                    * (ETA_0 * k * dl * s / (4.0 * PI * r));
                let e = element_field(f, [0.0, 0.0, dl], [r * s, 0.0, r * c]);
                let got_r = e[0] * s + e[2] * c;
                let got_t = e[0] * c + e[2] * (-s);
                if c.abs() > 1e-9 {
                    assert!(close(got_r, e_r, 1e-9), "{f} {r} {theta}");
                }
                assert!(close(got_t, e_t, 1e-9), "{f} {r} {theta}");
                assert_eq!(e[1].abs(), 0.0);
            }
        }
    }
}

/// Balanis, eq. 5-19b: E_φ of a small loop in the plane z = 0.
#[test]
fn small_loop_in_spherical_coordinates() {
    let area = 1e-3;
    for f in FREQUENCIES {
        let k = 2.0 * PI * f / C_0;
        for r in DISTANCES {
            for theta in [0.3f64, PI / 2.0] {
                let (s, c) = theta.sin_cos();
                let want = (Complex::ONE + near(k, r))
                    * wave(k, r)
                    * (ETA_0 * k * k * area * s / (4.0 * PI * r));
                let e = loop_field(f, [0.0, 0.0, area], [r * s, 0.0, r * c]);
                assert!(close(e[1], want, 1e-9), "{f} {r} {theta}");
                assert!(e[0].abs() + e[2].abs() < 1e-12 * want.abs());
            }
        }
    }
}

/// The textbook formulas for the far field, without reflection:
/// 6.283·10⁻⁷·f·L/r for the total common-mode current and 1.317·10⁻¹⁴·f²·A/r for a loop
/// (Paul, *Introduction to Electromagnetic Compatibility*, section 8.1).
#[test]
fn textbook_formulas_in_the_far_field() {
    let (f, r) = (100e6, 1000.0);
    let e = element_field(f, [0.1, 0.0, 0.0], [0.0, r, 0.0]);
    assert!((e[0].abs() / (6.2832e-7 * f * 0.1 / r) - 1.0).abs() < 1e-3);
    let e = loop_field(f, [0.0, 0.0, 1e-3], [0.0, r, 0.0]);
    assert!((e[0].abs() / (1.317e-14 * f * f * 1e-3 / r) - 1.0).abs() < 1e-3);
}

/// Half-wave dipole of two cables: E = 60 Ω·I/r broadside in the far field (Balanis, eq. 4-84). One half is a
/// cable of λ/4 with an open end whose current is largest at the converter; far away and broadside
/// it gives half of the field.
#[test]
fn quarter_wave_cable_is_half_of_a_half_wave_dipole() {
    let f = 300e6;
    let lambda = C_0 / f;
    let r = 1e4;
    let n = 2000;
    let dl = lambda / 4.0 / f64::from(n);
    let mut sum = Complex::ZERO;
    for i in 0..n {
        let d = (f64::from(i) + 0.5) * dl;
        let e = element_field(f, [dl, 0.0, 0.0], [d - lambda / 8.0, r, 0.0]);
        sum = sum + e[0] * (2.0 * PI / lambda * d).sin();
    }
    assert!(
        (sum.abs() * r / 30.0 - 1.0).abs() < 1e-3,
        "{}",
        sum.abs() * r
    );
}

/// Field of a straight wire along x from `a` to `b` with a current I'' = −k²I, given as
/// (I, dI/dx) at both ends. Two integrations by parts of (1/jωε)·(∂²/∂x² + k²)·A give the x component
/// from the ends alone, exactly and at every distance:
/// E_x = (η/jk)·[I·∂G/∂x' − I'·G] with G = e^(−jkR)/(4πR).
fn wire_x(k: f64, a: f64, b: f64, ends: [(Complex, Complex); 2], p: Vec3) -> Complex {
    let term = |x: f64, (i, di): (Complex, Complex)| {
        let r = ((p[0] - x).powi(2) + p[1] * p[1] + p[2] * p[2]).sqrt();
        let g = wave(k, r) * (1.0 / (4.0 * PI * r));
        // ∂G/∂x' = G·(1/r + jk)·(p_x − x')/r
        let dg = g * Complex::new(1.0 / r, k) * ((p[0] - x) / r);
        i * dg - di * g
    };
    (term(b, ends[1]) - term(a, ends[0])) * Complex::new(0.0, -ETA_0 / k)
}

/// A cable over the floor of a test site, broadside, against the closed form with an image: the
/// largest horizontal field over the antenna height for each far end.
#[test]
fn cable_against_the_closed_form_of_a_wire() {
    for length in [0.3, 1.5, 4.0] {
        for f in FREQUENCIES {
            let k = 2.0 * PI * f / C_0;
            let kl = k * length;
            let largest = if kl < PI / 2.0 { kl.sin() } else { 1.0 };
            // Current and its derivative along x at the converter (x = −L/2) and at the far end.
            let c = |re: f64| Complex::new(re, 0.0);
            let cases = [
                (
                    FarEnd::Low,
                    [(c(kl.cos()), c(k * kl.sin())), (c(1.0), c(0.0))],
                ),
                (
                    FarEnd::Open,
                    [
                        (c(kl.sin() / largest), c(-k * kl.cos() / largest)),
                        (c(0.0), c(-k / largest)),
                    ],
                ),
                (
                    FarEnd::Matched,
                    [
                        (Complex::ONE, J * -k),
                        (wave(k, length), J * wave(k, length) * -k),
                    ],
                ),
            ];
            for (end, ends) in cases {
                let cable = Cable {
                    far_end: Some(end),
                    route: Some(Route::Horizontal),
                    height: Some(0.8),
                    length,
                };
                for r in [3.0, 10.0] {
                    let setup = AntennaSetup {
                        distance: r,
                        site: Site::TestSite,
                    };
                    let got = cable_transfer(&cable, &setup, &[f]).unwrap();
                    let field = |z: f64| {
                        let at =
                            |h: f64| wire_x(k, -length / 2.0, length / 2.0, ends, [0.0, r, z - h]);
                        (at(0.8) - at(-0.8)).abs()
                    };
                    let broadside = (0..=600)
                        .map(|i| field(1.0 + 0.005 * f64::from(i)))
                        .fold(0.0, f64::max);
                    // Other directions and the vertical component can only give more; for a short
                    // cable broadside is the maximum of the horizontal one.
                    let more = got.high[0] - db(broadside);
                    assert!(more > -0.15, "{length} {f} {end:?} {r}: {more}");
                    assert_eq!(got.low, got.high);
                }
                // Bench without a plane: compare the kernel sum itself at 1 m.
                let step = 0.01;
                let n = (length / step).round() as usize;
                let mut sum = Complex::ZERO;
                for i in 0..n {
                    let d = (i as f64 + 0.5) * step;
                    let cur = match end {
                        FarEnd::Low => c((k * d).cos()),
                        FarEnd::Open => c((k * d).sin() / largest),
                        FarEnd::Matched => wave(k, length - d),
                    };
                    let x = length / 2.0 - d;
                    sum = sum + element_field(f, [step, 0.0, 0.0], [-x, 1.0, 0.05])[0] * cur;
                }
                let want = wire_x(k, -length / 2.0, length / 2.0, ends, [0.0, 1.0, 0.05]);
                assert!(close(sum, want, 1e-3), "{length} {f} {end:?}");
            }
        }
    }
}

/// Short vertical cable on the floor: the image doubles it. E at the antenna height z follows from
/// one element of twice the length in the middle of the plane.
#[test]
fn vertical_cable_on_the_floor() {
    let cable = Cable {
        length: 0.05,
        height: Some(0.05),
        route: Some(Route::Down),
        far_end: Some(FarEnd::Low),
    };
    let f = 30e6;
    let got = cable_transfer(&cable, &AntennaSetup::SITE_10_M, &[f]).unwrap();
    let e = element_field(f, [0.0, 0.0, 0.1], [0.0, 10.0, 1.0]);
    assert!((got.high[0] - db(e[2].abs())).abs() < 0.01);
}

/// What the plane of the bench does to a cable 50 mm above it.
#[test]
fn bench_with_and_without_a_plane() {
    let f = [30e6, 100e6, 300e6];
    let cable = Cable {
        far_end: Some(FarEnd::Low),
        ..Cable::new(1.5)
    };
    let t = cable_transfer(&cable, &AntennaSetup::BENCH_1_M, &f).unwrap();
    for k in 0..f.len() {
        assert!(t.high[k] - t.low[k] > 5.0, "{t:?}");
    }
    // The unknown far end only widens the band.
    let open = cable_transfer(&Cable::new(1.5), &AntennaSetup::BENCH_1_M, &f).unwrap();
    for k in 0..f.len() {
        assert!(open.low[k] <= t.low[k] && open.high[k] >= t.high[k]);
    }
}

/// Values of `tests/reference/emc/radiated-cable/oracle.py` of jouleon/jouleon in dB(Ω/m) for a cable of 1.5 m: another
/// formulation (vector potential of the current, scalar potential of its charge), other quadrature.
/// Far ends in the order low, open, matched.
#[test]
fn independent_calculation_with_potentials() {
    let ends = [FarEnd::Low, FarEnd::Open, FarEnd::Matched];
    let check = |setup: AntennaSetup, route, f: f64, want: [f64; 3], low: bool| {
        for (end, want) in ends.into_iter().zip(want) {
            let cable = Cable {
                route,
                far_end: Some(end),
                ..Cable::new(1.5)
            };
            let t = cable_transfer(&cable, &setup, &[f]).unwrap();
            let got = if low { t.low[0] } else { t.high[0] };
            assert!(
                (got - want).abs() < 0.1,
                "{setup:?} {route:?} {f} {end:?}: {got} {want}"
            );
        }
    };
    // Bench with and without its plane: which one is lower depends on far end and frequency.
    let bench = [
        (30e6, [3.74, 10.81, 10.08], [27.87, 23.86, 28.87]),
        (100e6, [21.14, -1.48, 21.19], [2.28, 33.61, 33.61]),
        (300e6, [29.04, 7.63, 29.49], [0.85, 33.61, 33.61]),
    ];
    for (f, plane, free) in bench {
        let pick = |choose: fn(f64, f64) -> f64| [0, 1, 2].map(|k| choose(plane[k], free[k]));
        check(AntennaSetup::BENCH_1_M, None, f, pick(f64::min), true);
        check(AntennaSetup::BENCH_1_M, None, f, pick(f64::max), false);
    }
    let site = [
        (
            30e6,
            [10.47, 6.46, 11.48],
            [15.26, 15.44, 17.52],
            [-1.81, -5.82, -0.80],
            [6.97, 7.16, 9.24],
        ),
        (
            100e6,
            [18.52, 28.36, 28.96],
            [23.88, 25.15, 27.65],
            [8.05, 16.19, 17.48],
            [15.29, 16.23, 18.88],
        ),
        (
            300e6,
            [29.36, 32.14, 36.78],
            [27.02, 26.20, 27.89],
            [20.53, 23.07, 27.82],
            [17.19, 10.76, 17.95],
        ),
    ];
    for (f, across_3, down_3, across_10, down_10) in site {
        for (setup, route, want) in [
            (AntennaSetup::SITE_3_M, Route::Horizontal, across_3),
            (AntennaSetup::SITE_3_M, Route::Down, down_3),
            (AntennaSetup::SITE_10_M, Route::Horizontal, across_10),
            (AntennaSetup::SITE_10_M, Route::Down, down_10),
        ] {
            check(setup, Some(route), f, want, false);
        }
    }
}

/// The current distribution is an assumption. NEC-2 (`tests/nec2/radiated_cable.py`) calculates it for a
/// wire of 1 mm radius over an ideal plane that is fed at the converter; the field per largest current then is, in
/// dB(Ω/m), at 1 m from a cable of 1.5 m:
#[test]
fn current_distribution_of_nec2() {
    let f = [30e6, 50e6, 75e6, 150e6];
    for (end, want) in [
        (FarEnd::Low, [3.6, 10.0, 17.4, 17.8]),
        (FarEnd::Open, [10.6, 9.5, 8.8, 19.7]),
    ] {
        let cable = Cable {
            far_end: Some(end),
            ..Cable::new(1.5)
        };
        let t = cable_transfer(&cable, &AntennaSetup::BENCH_1_M, &f).unwrap();
        for (got, want) in t.low.iter().zip(want) {
            assert!((got - want).abs() < 0.5, "{end:?}: {got} {want}");
        }
    }
}

#[test]
fn allowed_current_gives_exactly_the_limit() {
    let f = frequencies(61);
    let t = cable_transfer(&Cable::new(1.0), &AntennaSetup::SITE_10_M, &f).unwrap();
    let limit = LimitLine {
        points: [(30e6, 30.0), (230e6, 30.0), (230e6, 37.0), (1e9, 37.0)]
            .map(|(f, level)| LimitPoint { f, level })
            .to_vec(),
    };
    let allowed = t.allowed_current(&limit).unwrap();
    assert_eq!(allowed.len(), f.len());
    let level: Vec<f64> = allowed.iter().map(|a| a.low).collect();
    let field = t.field(&f, &level).unwrap();
    for m in field.margins(&limit).unwrap() {
        assert!(m.margin.abs() < 1e-9);
    }
    assert!(allowed.iter().all(|a| a.high >= a.low));
    // 1 m, 30 MHz, 10 m: some µA, not mA.
    assert!((5.0..35.0).contains(&level[0]), "{}", level[0]);
}

/// Two points of a current that falls by 20 dB per decade: the field is transfer + 40 − 20·lg(f / 30 MHz) at every
/// calculated frequency, also at the resonances between the points.
#[test]
fn a_sparse_current_misses_no_resonance() {
    let grid = frequencies(101);
    let t = cable_transfer(&Cable::new(3.0), &AntennaSetup::SITE_3_M, &grid).unwrap();
    let field = t.field(&[30e6, 300e6], &[40.0, 20.0]).unwrap();
    assert_eq!(field.f, grid);
    for (k, f) in grid.iter().enumerate() {
        let want = t.high[k] + 40.0 - 20.0 * (f / 30e6).log10();
        assert!((field.high[k] - want).abs() < 1e-9, "{f}");
    }
    // Wider than the range, with a step at 100 MHz: both levels are there.
    let f = [1e6, 100e6, 100e6, 1e9];
    let field = t.field(&f, &[10.0, 10.0, 30.0, 30.0]).unwrap();
    assert_eq!((field.f[0], field.f.last()), (30e6, grid.last()));
    let at_step: Vec<f64> = (0..field.f.len())
        .filter(|&k| field.f[k] == 100e6)
        .map(|k| field.high[k])
        .collect();
    assert_eq!(at_step.len(), 2);
    assert!((at_step[1] - at_step[0] - 20.0).abs() < 1e-9);
}

#[test]
fn between_the_calculated_frequencies() {
    let cable = Cable::new(1.5);
    let grid = cable_transfer(&cable, &AntennaSetup::SITE_3_M, &frequencies(151)).unwrap();
    let f = [33.3e6, 88.8e6, 211e6, 287e6];
    let exact = cable_transfer(&cable, &AntennaSetup::SITE_3_M, &f).unwrap();
    for (k, &f) in f.iter().enumerate() {
        let [_, high] = grid.at(f).unwrap();
        assert!((high - exact.high[k]).abs() < 0.2, "{f}");
    }
    assert!(grid.at(29e6).is_none() && grid.at(301e6).is_none());
    assert_eq!(grid.at(30e6), Some([grid.low[0], grid.high[0]]));
}

#[test]
fn loops_that_are_not_small_are_refused() {
    let f = frequencies(20);
    let source = |area| Loop { area, height: None };
    let t = loop_transfer(&source(1e-3), &AntennaSetup::BENCH_1_M, &f).unwrap();
    assert_eq!(t.f.len(), 20);
    // 0.02 m²: 0.16 m diameter, a tenth of the wavelength at 188 MHz.
    let t = loop_transfer(&source(0.02), &AntennaSetup::SITE_10_M, &f).unwrap();
    assert!(*t.f.last().unwrap() <= 187.9e6 && t.f.len() < 20);
    assert!(loop_transfer(&source(0.05), &AntennaSetup::BENCH_1_M, &f).is_err());
    assert!(loop_transfer(&source(1.0), &AntennaSetup::SITE_10_M, &f).is_err());
}

/// A loop over the floor at 10 m: directly and by its image, which adds up at most to twice the free field.
#[test]
fn loop_over_the_floor() {
    let source = Loop {
        area: 1e-3,
        height: None,
    };
    for f in FREQUENCIES {
        let t = loop_transfer(&source, &AntennaSetup::SITE_10_M, &[f]).unwrap();
        let free = loop_field(f, [0.0, 0.0, 1e-3], [0.0, 10.0, 0.0])[0].abs();
        let more = t.high[0] - db(free);
        assert!((-1.0..6.03).contains(&more), "{f}: {more}");
    }
}

#[test]
fn bad_input_is_an_error() {
    let f = [30e6, 100e6];
    let setup = AntennaSetup::SITE_3_M;
    for length in [0.0, -1.0, f64::NAN, 11.0, f64::INFINITY] {
        assert!(cable_transfer(&Cable::new(length), &setup, &f).is_err());
    }
    for height in [0.0, f64::NAN, 5.0] {
        let cable = Cable {
            height: Some(height),
            ..Cable::new(1.0)
        };
        assert!(cable_transfer(&cable, &setup, &f).is_err());
    }
    for distance in [0.0, 0.1, f64::NAN, 100.0] {
        let setup = AntennaSetup {
            distance,
            site: Site::Bench,
        };
        assert!(cable_transfer(&Cable::new(1.0), &setup, &f).is_err());
    }
    for f in [
        vec![],
        vec![1e6],
        vec![1e9],
        vec![100e6, 50e6],
        vec![f64::NAN],
    ] {
        assert!(cable_transfer(&Cable::new(1.0), &setup, &f).is_err());
    }
    let t = cable_transfer(&Cable::new(1.0), &setup, &f).unwrap();
    assert!(t.field(&f, &[1.0]).is_err());
    assert!(t.field(&f, &[1.0, f64::NAN]).is_err());
    assert!(t.field(&[2.0, 1.0], &[1.0, 1.0]).is_err());
}

/// 0 dBµA = 1 µA, 20 dBµA = 10 µA, 60 dBµA = 1 mA.
#[test]
fn levels_of_a_current() {
    for (level, i) in [(0.0, 1e-6), (20.0, 1e-5), (60.0, 1e-3), (-20.0, 1e-7)] {
        assert!((from_dbua(level) / i - 1.0).abs() < 1e-12);
        assert!((dbua(i) - level).abs() < 1e-9);
    }
}
