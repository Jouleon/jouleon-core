#!/usr/bin/env python3
"""Independent reference for tests/emc_real_edges.rs: disturbance voltage of a phase-shifted full
bridge with a transformer and of a half bridge with IGBTs, in ngspice.

The MOSFET, its diode and the evaluation are those of double_pulse.py and conducted_emission.py; the
transformer is a pair of coupled inductors (K), the IGBT a behavioural source with a charge for the
tail. It does not use jouleon-core.

    python3 tests/ngspice/transformer_igbt_emission.py bridge|igbt [TMAX in s] [periods]

needs ngspice (version 42).
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import conducted_emission as ce
from double_pulse import COLD, charge, charge_branch, mosfet, overdrive

T_EDGE = ce.T_EDGE
T_DEAD = 200e-9
HARMONICS = {
    "bridge": [2, 3, 4, 5, 8, 9, 11, 20, 21, 50, 51, 100, 101, 150, 151, 200, 201, 250, 251, 299, 300],
    "igbt": [8, 9, 11, 20, 21, 51, 101, 151, 201, 301, 401, 499, 599],
}


def gate(c, t_on, t_off, period):
    """On from t_on to t_off (start of the ramps); t_off < t_on: on at the start."""
    a, b, t0, width = (c.V_OFF, c.V_ON, t_on, t_off - t_on)
    if t_off < t_on:
        a, b, t0, width = (c.V_ON, c.V_OFF, t_off, t_on - t_off)
    return f"PULSE({a} {b} {t0} {T_EDGE} {T_EDGE} {width - T_EDGE} {period})"


def device(c, n, drain, source, pulse, i0, chip):
    return f"""
Ld{n} {drain} d{n} {c.L_D} ic={i0}
Ls{n} s{n} {source} {c.L_S} ic={i0}
Vg{n} a{n} s{n} {pulse}
Rg{n} a{n} b{n} {c.R_G_ON}
Lg{n} b{n} g{n} {c.L_G}
{chip(c, n, f'd{n}', f'g{n}', f's{n}')}"""


def igbt(c, n, d, g, s):
    """The MOSFET of double_pulse.py with another current source: static current I_s behind the
    junction, and the part KAPPA of it through a charge with the time constant TAIL."""
    lines = mosfet(c, n, d, g, s).splitlines()
    lines = [x for x in lines if not x.startswith("Bch")]
    vce = f"v({d},{s})"
    u = f"(({vce}-{c.VCE0!r})/{c.VCE_S!r})"
    ov = f"({c.SMOOTH!r}*ln(1+exp(min((v({g},{s})-{c.VTH!r})/{c.SMOOTH!r},80)))+1e-9)"
    x = f"min(v(vj{n})/({c.KV!r}*pow({ov},{c.ALPHA / 2!r})),1)"
    tail = f"({vce} > 0 ? 1-exp(-min(pow({vce}/0.2,2),400)) : 0)"
    collector = f"({1 - c.KAPPA!r}*v(is{n}) + 1e-9*v(qt{n})/{c.TAIL!r}*{tail})"
    body = next(x for x in lines if x.startswith("Bbd")).split("i = ")[1]
    return "\n".join(lines) + f"""
Bvj{n} vj{n} 0 v = {c.VCE_S!r}*({u} > 40 ? {u} : ln(1+exp(min({u},40))))
Bis{n} is{n} 0 v = {c.K!r}*pow({ov},{c.ALPHA!r})*{x}*(2-{x})*(1+{c.LAM!r}*v(vj{n}))
* tail charge in nC as the voltage of qt{n}
Bch{n} {d} {s} i = {collector}
Cqt{n} qt{n} 0 1n
Bqt{n} 0 qt{n} i = {c.KAPPA!r}*v(is{n}) - 1e-9*v(qt{n})/{c.TAIL!r}
* heat in mJ as the voltage of h{n}
Bh{n} 0 h{n} i = 1e3*{vce}*({collector} - ({body}))
Ch{n} h{n} 0 1"""


def diode(n, a, k):
    """Rectifier diode: Lauritzen-Ma with V_F0 = 1.2 V, 30 mOhm, tau = 15 ns, T_M = 10 ns, and a
    junction capacitance of 400 pF at 0 V, 80 pF from 100 V on."""
    v0, r, s, tau, tm = 1.2, 0.03, 0.05, 15e-9, 10e-9
    qe = f"{(tau + tm) * s / r!r}*ln(1+exp(min((v({a},{k})-{v0})/{s},400)))"
    return f"""
Bd{n} {a} {k} i = ({qe} - 1e-9*v(qn{n}))/{tm!r}
Cqn{n} qn{n} 0 1n
Bqn{n} 0 qn{n} i = ({qe} - 1e-9*v(qn{n}))/{tm!r} - 1e-9*v(qn{n})/{tau!r}
{charge_branch(f"j{n}", k, a, charge(f"v({k},{a})", 400e-12, 80e-12, 100.0))}"""


def input_side(i_in):
    return f"""
Vs q n0 400
Rs q p0 1
{ce.network('p', 'p0', 'p1', 198).replace('ic=7.5', f'ic={i_in}')}
{ce.network('n', 'n0', 'n1', -198).replace('ic=7.5', f'ic={-i_in}')}
Cx p1 x1 10u ic=396
Rx x1 x2 5m
Lx x2 n1 20n
Cd p1 y1 1u ic=396
Rd y1 y2 20m
Ld y2 n1 10n
Cyp p1 0 4.7n ic=198
Cyn n1 0 4.7n ic=-198"""


def charge_at(v, c0, c1, v1):
    """The charge of `charge` as a number."""
    if v < 0:
        return c0 * v
    v2 = min(v, v1)
    return c0 * v2 + (c1 - c0) / (2 * v1) * v2 * v2 + c1 * (v - v2)


# State of the bridge with ideal switches at 0.51 T, in the middle of a power interval, from
# which the test starts its run with real devices. The currents of a transformer without a load on
# its magnetizing inductance settle over hundreds of periods, so both calculations start from the
# same state and compare the third period.
START = dict(
    i_an=3.6806, i_an2=-3.6851, v_s=198.1552, v_s2=-198.1510, v_c=198.1705, v_c2=-198.1704,
    v_x=396.4440, v_d=396.4356, v_y=198.1286, v_y2=-198.3013, i_1=-6.80112, i_2=13.63395,
    v_w1=-196.4202, v_w2=7.5269, v_sn=188.7149, i_o=13.63377,
    v_off=396.1578, v_on=0.27204, v_block=190.3296, v_f=1.60902,
)  # fmt: skip


def bridge(c):
    t, z = ce.T, SimpleNamespace(**START)
    l_m, l_1, l_2, n = 300e-6, 3e-6, 0.5e-6, 0.5
    a, b = l_m + l_1, l_m * n * n + l_2
    start = {}

    def dev(k, d, s, on, off):
        """`on`, `off` in periods from the start of the PWM."""
        on, off = (on - 0.51) % 1, (off - 0.51) % 1
        conducts = off < on
        v_ds, v_gs = (z.v_on, c.V_ON) if conducts else (z.v_off, c.V_OFF)
        start[f"Cgs{k}"] = v_gs
        start[f"Cqgd{k}"] = 1e9 * charge_at(v_ds - v_gs, c.CGD0, c.CGD1, c.V1GD)
        start[f"Cqds{k}"] = 1e9 * charge_at(v_ds, c.CDS0, c.CDS1, c.V1DS)
        pulse = gate(c, on * t + T_DEAD, off * t, t)
        return device(c, k, d, s, pulse, 6.80112 if conducts else 0, mosfet)

    def rectifier(k, anode, cathode, conducts):
        start[f"Cqn{k}"] = 15 * z.i_o if conducts else 0
        v = -z.v_f if conducts else z.v_block
        start[f"Cqj{k}"] = 1e9 * charge_at(v, 400e-12, 80e-12, 100.0)
        return diode(k, anode, cathode)

    text = f"""full bridge with transformer
Vs q n0 400
Rs q p0 1
Lp p0 p1 5u ic={z.i_an}
Csp p0 0 1u ic={z.v_s}
Rbp p0 0 1meg
Ccp p1 mp 0.1u ic={z.v_c}
Rmp mp 0 50
Ln n0 n1 5u ic={z.i_an2}
Csn n0 0 1u ic={z.v_s2}
Rbn n0 0 1meg
Ccn n1 mn 0.1u ic={z.v_c2}
Rmn mn 0 50
Cx p1 x1 10u ic={z.v_x}
Rx x1 x2 5m
Lx x2 n1 20n
Cd p1 y1 1u ic={z.v_d}
Rd y1 y2 20m
Ld y2 n1 10n
Cyp p1 0 4.7n ic={z.v_y}
Cyn n1 0 4.7n ic={z.v_y2}
{dev(1, 'p1', 'a', 0.85, 0.35)}
{dev(2, 'a', 'n1', 0.35, 0.85)}
{dev(3, 'p1', 'b', 0.15, 0.65)}
{dev(4, 'b', 'n1', 0.65, 0.15)}
R1 a tp 0.1
L1 tp b {a!r} ic={z.i_1}
R2 e1 ts 0.03
L2 ts f {b!r} ic={z.i_2}
K1 L1 L2 {l_m * n / math.sqrt(a * b)!r}
Cw1 a e1 40p ic={z.v_w1}
Cw2 b f 40p ic={z.v_w2}
{rectifier(5, 'e1', 'o', False)}
{rectifier(6, 'f', 'o', True)}
{rectifier(7, '0', 'e1', True)}
{rectifier(8, '0', 'f', False)}
Rsnub o sn 47
Csnub sn 0 470p ic={z.v_sn}
Lo o r 30u ic={z.i_o}
Ro r 0 8"""
    lines = (f"{x} ic={start[x.split()[0]]!r}" if x and x.split()[0] in start else x
             for x in text.splitlines())  # fmt: skip
    return "\n".join(lines)


def half_bridge(c):
    t = ce.T
    return f"""half bridge with IGBTs
{input_side(7.5)}
{device(c, 1, 'p1', 'sw', gate(c, T_DEAD, t / 2, t), 0, igbt)}
{device(c, 2, 'sw', 'n1', gate(c, t / 2 + T_DEAD, t, t), 0, igbt)}
Cpar sw 0 100p ic=-198
Iload sw n1 15"""


def main():
    case = sys.argv[1]
    t_max = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-10
    periods = int(sys.argv[3]) if len(sys.argv) > 3 else (3 if case == "bridge" else 6)
    c = SimpleNamespace(**COLD)

    if case == "igbt":
        ce.T = 20e-6
        for k, v in dict(
            R_G_ON=17.0, R_G_OFF=17.0, VTH=6.0, K=1.2, ALPHA=1.8, SMOOTH=0.2, R_ON=0.030,
            LAM=0.001, V_OFF=-8.0, CGS=3e-9, CGD0=1.0e-9, CGD1=0.04e-9, V1GD=60.0,
            CDS0=1.0e-9, CDS1=0.1e-9, V1DS=100.0, VF0=1.3, RF=0.02, TAU=100e-9, TM=60e-9,
            VCE0=0.9, VCE_S=0.05, KAPPA=0.25, TAIL=250e-9,
        ).items():  # fmt: skip
            setattr(c, k, v)
    c.KV = 2 * c.K * overdrive(c) ** c.ALPHA * c.R_ON / overdrive(c) ** (c.ALPHA / 2)
    t = ce.T
    circuit = bridge(c) if case == "bridge" else half_bridge(c)
    probes = "v(mp) v(mn)" + (" v(h1) v(h2)" if case == "igbt" else "")
    with tempfile.TemporaryDirectory() as tmp:
        out, cir = Path(tmp) / "out.txt", Path(tmp) / "c.cir"
        cir.write_text(f"""{circuit}
.options reltol=1e-4 abstol=1e-6 vntol=1e-5 chgtol=1e-14 method=gear itl4=100
.save {probes}
.control
set wr_singlescale
set numdgt=12
tran 1e-9 {periods * t} {(periods - 2) * t} {t_max} uic
wrdata {out} {probes}
quit
.endc
.end
""")
        p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True)
        if not out.exists():
            raise SystemExit(p.stdout[-3000:] + p.stderr[-3000:])
        rows = [[float(x) for x in line.split()] for line in out.read_text().splitlines()]
    ts, vp, vn, *heat = (list(x) for x in zip(*rows))
    end = periods * t
    if ts[-1] < 0.9999 * end:
        raise SystemExit(p.stdout[-3000:] + p.stderr[-3000:])
    level = lambda z: 20 * math.log10(max(abs(z), 1e-12) / 1e-6)
    table = []
    for a in (end - 2 * t, end - t * (1 + 1e-9)):
        tp, yp = ce.period(ts, vp, a)
        tn, yn = ce.period(ts, vn, a)
        table.append([])
        for k in HARMONICS[case]:
            zp, zn = ce.phasor(tp, yp, k), ce.phasor(tn, yn, k)
            table[-1].append([level(z) for z in (zp, zn, (zp + zn) / 2, (zp - zn) / 2)])
    for k, h in enumerate(heat):
        first = next(x for x, y in zip(h, ts) if y >= end - t)
        print(f"// loss of Q{k + 1}: {(h[-1] - first) * 1e-3 / t:.3f} W")
    print("// harmonic, line 1, line 2, common mode, differential mode in dBuV")
    for k, before, row in zip(HARMONICS[case], *table):
        change = max(abs(a - b) for a, b in zip(before[:2], row[:2]))
        print(f"({k}, [{', '.join(f'{x:.2f}' for x in row)}]), // change {change:.2f}")


if __name__ == "__main__":
    main()
