#!/usr/bin/env python3
"""Independent reference for tests/circuit_detailed.rs: double-pulse edges in ngspice.

Writes the half bridge of `reference_bridge()` as an ngspice netlist with behavioural sources
(channel current, charges of the capacitances, Lauritzen-Ma diode), runs the turn-on and the
turn-off and prints the figures that the Rust test compares. It does not use jouleon-core.

    python3 tests/ngspice/double_pulse.py        # needs ngspice (tested with version 42)

The ngspice values in the Rust test come from this script. Halving TMAX moves them by less than
2e-5 relative, their own error. (RELTOL = 1e-5 or TMAX = 5 ps end with "timestep too small": the
voltage of a node between two inductances is L*di/dt, whose round-off grows with 1/h^2.)
"""
import math
import subprocess
import tempfile
from pathlib import Path

V_BUS, I_LOAD = 400.0, 30.0
V_ON, V_OFF, T_EDGE = 15.0, -4.0, 5e-9
R_G = 10.0 + 2.0  # external plus internal
L_D, L_S, L_G = 3e-9, 5e-9, 4e-9
L_LOOP, R_LOOP = 12e-9, 0.1
WINDOW = 400e-9
TMAX, RELTOL = 2e-11, 1e-4

# Alpha-power channel at 25 degC; K_v follows from R_DS(on) = 40 mOhm at V_ON.
VTH, K, ALPHA, LAM, SMOOTH, R_ON = 5.0, 6.0, 1.6, 0.003, 0.2, 0.040
OV = SMOOTH * math.log(1 + math.exp((V_ON - VTH) / SMOOTH))
KV = 2 * K * OV**ALPHA * R_ON / OV ** (ALPHA / 2)

# Capacitances: C_GS constant; C_GD and C_DS linear in v from v = 0 to V1, then constant.
CGS = 2.0e-9
CGD0, CGD1, V1GD = 0.4e-9, 0.02e-9, 60.0
CDS0, CDS1, V1DS = 1.5e-9, 0.15e-9, 100.0

# Body diode with recovery.
VF0, RF, SD, TAU, TM = 2.5, 0.02, 0.05, 20e-9, 12e-9


def charge(v, c0, c1, v1):
    """Q(v) of a capacitance c0 (v < 0), linear to c1 at v1, then constant."""
    q1 = 0.5 * (c0 + c1) * v1
    return (
        f"({v} < 0 ? {c0!r}*({v}) : (({v}) < {v1!r} ? {c0!r}*({v})"
        f"+{(c1 - c0) / (2 * v1)!r}*({v})*({v}) : {q1!r}+{c1!r}*(({v})-{v1!r})))"
    )


def charge_branch(name, a, b, q):
    """Current dq/dt from a to b: the charge in nC as a voltage across 1 nF, its current copied."""
    return f"""Bq{name} q{name} 0 v = 1e9*{q}
Cq{name} q{name} x{name} 1n
Vq{name} x{name} 0 0
Fq{name} {a} {b} Vq{name} 1"""


def mosfet(n, d, g, s):
    """Chip of a MOSFET with nodes d, g, s."""

    def forward(vgs, vds):
        ov = f"({SMOOTH!r}*ln(1+exp(min(({vgs}-{VTH!r})/{SMOOTH!r},80))+1e-26))"
        sat = f"({K!r}*pow({ov},{ALPHA!r}))"
        x = f"min(({vds})/({KV!r}*pow({ov},{ALPHA / 2!r})),1)"
        return f"{sat}*{x}*(2-{x})*(1+{LAM!r}*({vds}))"

    vgs, vds, vgd = f"v({g},{s})", f"v({d},{s})", f"v({g},{d})"
    qe = f"{(TAU + TM) * SD / RF!r}*ln(1+exp(min((v({s},{d})-{VF0!r})/{SD!r},400)))"
    return f"""
Bch{n} {d} {s} i = {vds} >= 0 ? {forward(vgs, vds)} : -({forward(vgd, f'v({s},{d})')})
Cgs{n} {g} {s} {CGS!r}
{charge_branch(f"gd{n}", d, g, charge(f"v({d},{g})", CGD0, CGD1, V1GD))}
{charge_branch(f"ds{n}", d, s, charge(vds, CDS0, CDS1, V1DS))}
* stored charge q_M in nC as the voltage of qm{n}; dq_M/dt = i - q_M/tau
Bbd{n} {s} {d} i = ({qe} - 1e-9*v(qm{n}))/{TM!r}
Cqm{n} qm{n} 0 1n
Bqm{n} 0 qm{n} i = ({qe} - 1e-9*v(qm{n}))/{TM!r} - 1e-9*v(qm{n})/{TAU!r}
"""


def netlist(on, out):
    a, b = (V_OFF, V_ON) if on else (V_ON, V_OFF)
    t0 = 20e-9
    return f"""double pulse, turn-{'on' if on else 'off'}
Vbus bus 0 {V_BUS}
Iload bus sw {I_LOAD}
Rloop bus m {R_LOOP}
Lloop m p {L_LOOP}
* tested device (low side)
Ld1 sw d1 {L_D}
Ls1 s1 0 {L_S}
Vg1 a1 s1 PWL(0 {a} {t0} {a} {t0 + T_EDGE} {b})
Rg1 a1 b1 {R_G}
Lg1 b1 g1 {L_G}
{mosfet(1, 'd1', 'g1', 's1')}
* freewheeling device (high side), gate held off
Ld2 p d2 {L_D}
Ls2 s2 sw {L_S}
Vg2 a2 s2 {V_OFF}
Rg2 a2 b2 {R_G}
Lg2 b2 g2 {L_G}
{mosfet(2, 'd2', 'g2', 's2')}
.options reltol={RELTOL} abstol=1e-6 vntol=1e-4 chgtol=1e-14 method=gear itl4=100
.control
set wr_singlescale
set numdgt=12
tran 1e-10 {t0 + WINDOW} 0 {TMAX}
wrdata {out} v(d1,s1) v(g1,s1) i(Ld1) v(d2,s2) i(Ld2) v(g2,s2)
quit
.endc
.end
"""


def run(on):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.txt"
        cir = Path(tmp) / "dp.cir"
        cir.write_text(netlist(on, out))
        p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True)
        if not out.exists():
            raise SystemExit(p.stdout + p.stderr)
        rows = [[float(x) for x in line.split()] for line in out.read_text().splitlines()]
    cols = list(zip(*rows))
    cols[0] = [t - 20e-9 for t in cols[0]]
    return cols


def cross(t, y, t_from, level, rising):
    for k in range(1, len(t)):
        if t[k] >= t_from and (y[k] >= level if rising else y[k] <= level):
            f = (level - y[k - 1]) / (y[k] - y[k - 1])
            return t[k - 1] + f * (t[k] - t[k - 1])
    raise SystemExit("no crossing")


def integral(t, y, a, b):
    s = 0.0
    for k in range(1, len(t)):
        lo, hi = max(t[k - 1], a), min(t[k], b)
        if hi > lo:
            at = lambda x: y[k - 1] + (y[k] - y[k - 1]) * (x - t[k - 1]) / (t[k] - t[k - 1])
            s += 0.5 * (at(lo) + at(hi)) * (hi - lo)
    return s


def main():
    swing = V_ON - V_OFF
    t, vds, vgs, i, vds2, _, vgs2 = run(True)
    v_static = vds[-1]
    a = cross(t, vgs, 0, V_OFF + 0.1 * swing, True)
    b = cross(t, vds, a, v_static + 0.02 * V_BUS, False)
    v90 = cross(t, vds, 0, 0.9 * V_BUS, False)
    v10 = cross(t, vds, v90, 0.1 * V_BUS, False)
    print(f"turn-on : e_on = {integral(t, [x * y for x, y in zip(vds, i)], a, b):.5e} J")
    print(f"          t_start = {a:.5e} s, t_end = {b:.5e} s")
    print(f"          dv_dt = {0.8 * V_BUS / (v10 - v90):.5e} V/s, i_d_peak = {max(i):.4f} A")
    print(f"          freewheel_v_peak = {max(vds2):.3f} V, freewheel_v_gs_peak = {max(vgs2):.4f} V")
    t, vds, vgs, i, *_ = run(False)
    a = cross(t, vgs, 0, V_OFF + 0.9 * swing, False)
    v10 = cross(t, vds, 0, 0.1 * V_BUS, True)
    v90 = cross(t, vds, v10, 0.9 * V_BUS, True)
    b = cross(t, i, v90, 0.02 * I_LOAD, False)
    print(f"turn-off: e_off = {integral(t, [x * y for x, y in zip(vds, i)], a, b):.5e} J")
    print(f"          t_start = {a:.5e} s, t_end = {b:.5e} s")
    print(f"          dv_dt = {0.8 * V_BUS / (v90 - v10):.5e} V/s, v_ds_peak = {max(vds):.3f} V")


if __name__ == "__main__":
    main()
