#!/usr/bin/env python3
"""Independent reference for tests/emc_conducted.rs: disturbance voltage of a half bridge at two
5 uH artificial networks in ngspice, with the device model of double_pulse.py.

Runs the bridge until it repeats and prints the levels of some harmonics in dBuV. It does not use
jouleon-core; the Fourier integral is a sum over the straight lines between the time points.

    python3 tests/ngspice/conducted_emission.py [TMAX in s] [filter]   # needs ngspice (version 42)

With "filter" a line filter lies between the networks and the bridge: in each line 50 uH with 10 pF and
300 ohm in parallel, and 100 nF with 8 nH and 0.5 ohm from each line to the reference on the side of the
networks.
With TMAX = 0.1 ns instead of 0.2 ns (3 minutes) no level moves by more than 0.01 dB.
"""
import cmath
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from double_pulse import COLD, mosfet, overdrive

T, T_DEAD, T_EDGE = 10e-6, 200e-9, 5e-9
# The filter needs longer to settle.
PERIODS = 41 if "filter" in sys.argv else 21
HARMONICS = [2, 3, 5, 10, 11, 20, 21, 50, 51, 100, 101, 150, 151, 200, 201, 250, 251, 299, 300]


def gate(c, t_on, t_off):
    """High from t_on to t_off in every period, start of the ramps at these times."""
    return f"PULSE({c.V_OFF} {c.V_ON} {t_on} {T_EDGE} {T_EDGE} {t_off - t_on - T_EDGE} {T})"


def device(c, n, drain, source, t_on, t_off):
    return f"""
Ld{n} {drain} d{n} {c.L_D}
Ls{n} s{n} {source} {c.L_S}
Vg{n} a{n} s{n} {gate(c, t_on, t_off)}
Rg{n} a{n} b{n} {c.R_G_ON}
Lg{n} b{n} g{n} {c.L_G}
{mosfet(c, n, f'd{n}', f'g{n}', f's{n}')}"""


def network(k, supply, equipment, v0):
    return f"""
L{k} {supply} {equipment} 5u ic=7.5
Cs{k} {supply} 0 1u ic={v0}
Rb{k} {supply} 0 1meg
Cc{k} {equipment} m{k} 0.1u ic={v0}
Rm{k} m{k} 0 50"""


def line_filter(k, network_side, bridge_side, v0):
    return f"""
Lf{k} {network_side} {bridge_side} 50u ic=7.5
Cf{k} {network_side} {bridge_side} 10p ic=0
Rf{k} {network_side} {bridge_side} 300
Cg{k} {network_side} g1{k} 100n ic={v0}
Lg{k}y g1{k} g2{k} 8n ic=0
Rg{k}y g2{k} 0 0.5"""


def netlist(c, out, t_max, filtered):
    # Nodes of the networks: the bridge itself, or the other side of the filter.
    np, nn = ("f1", "f2") if filtered else ("p1", "n1")
    parts = line_filter("p", np, "p1", 196) + line_filter("n", nn, "n1", -196) if filtered else ""
    return f"""conducted emission of a half bridge
Vs q n0 400
Rs q p0 1
{network('p', 'p0', np, 196)}
{network('n', 'n0', nn, -196)}{parts}
* input capacitor and capacitor at the bridge, with ESR and ESL
Cx p1 x1 10u ic=392
Rx x1 x2 5m
Lx x2 n1 20n
Cd p1 y1 1u ic=392
Rd y1 y2 20m
Ld y2 n1 10n
Cyp p1 0 4.7n ic=196
Cyn n1 0 4.7n ic=-196
{device(c, 1, 'p1', 'sw', T_DEAD, T / 2)}
{device(c, 2, 'sw', 'n1', T / 2 + T_DEAD, T)}
Cpar sw 0 100p ic=-196
Iload sw n1 15
.options reltol=1e-4 abstol=1e-6 vntol=1e-5 chgtol=1e-14 method=gear itl4=100
.save v(mp) v(mn)
.control
set wr_singlescale
set numdgt=12
tran 1e-9 {PERIODS * T} {(PERIODS - 2) * T} {t_max} uic
wrdata {out} v(mp) v(mn)
quit
.endc
.end
"""


def phasor(t, y, k):
    """RMS phasor of harmonic k: exact integral of the straight lines between the points."""
    w = 2 * math.pi * k / T
    s = 0
    for t0, t1, y0, y1 in zip(t, t[1:], y, y[1:]):
        h = t1 - t0
        if h <= 0:
            continue
        e0, e1 = cmath.exp(-1j * w * t0), cmath.exp(-1j * w * t1)
        s += (y1 * e1 - y0 * e0) * 1j / w + (y1 - y0) / h * (e1 - e0) / w**2
    return math.sqrt(2) * s / T


def period(t, y, a):
    """Points of y in [a, a + T], interpolated at the ends, without a straight drift."""
    def at(x):
        k = next(k for k in range(1, len(t)) if t[k] >= x)
        return y[k - 1] + (y[k] - y[k - 1]) * (x - t[k - 1]) / (t[k] - t[k - 1])

    ts = [0.0] + [x - a for x in t if a < x < a + T] + [T]
    ys = [at(a)] + [v for x, v in zip(t, y) if a < x < a + T] + [at(a + T)]
    gap = ys[-1] - ys[0]
    return ts, [v - gap * x / T for x, v in zip(ts, ys)]


def main():
    args = [a for a in sys.argv[1:] if a != "filter"]
    t_max = float(args[0]) if args else 2e-10
    c = SimpleNamespace(**COLD)
    ov = overdrive(c)
    c.KV = 2 * c.K * ov**c.ALPHA * c.R_ON / ov ** (c.ALPHA / 2)
    with tempfile.TemporaryDirectory() as tmp:
        out, cir = Path(tmp) / "out.txt", Path(tmp) / "ce.cir"
        cir.write_text(netlist(c, out, t_max, "filter" in sys.argv))
        p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True)
        if not out.exists():
            raise SystemExit(p.stdout + p.stderr)
        rows = [[float(x) for x in line.split()] for line in out.read_text().splitlines()]
    t, vp, vn = (list(x) for x in zip(*rows))
    level = lambda z: 20 * math.log10(max(abs(z), 1e-12) / 1e-6)
    end = PERIODS * T
    if t[-1] < 0.9999 * end:
        raise SystemExit(p.stdout + p.stderr)
    table = []
    for a in (end - 2 * T, end - T * (1 + 1e-9)):
        tp, yp = period(t, vp, a)
        tn, yn = period(t, vn, a)
        table.append([])
        for k in HARMONICS:
            zp, zn = phasor(tp, yp, k), phasor(tn, yn, k)
            table[-1].append([level(z) for z in (zp, zn, (zp + zn) / 2, (zp - zn) / 2)])
    print("// harmonic, line 1, line 2, common mode, differential mode in dBuV")
    for k, row in zip(HARMONICS, table[1]):
        print(f"({k}, [{', '.join(f'{x:.2f}' for x in row)}]),")
    change = max(abs(a - b) for x, y in zip(*table) for a, b in zip(x[:2], y[:2]) if a > 30)
    print(f"// largest change from the period before: {change:.3f} dB")


if __name__ == "__main__":
    main()
