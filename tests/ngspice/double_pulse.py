#!/usr/bin/env python3
"""Independent reference for tests/circuit_detailed.rs: double-pulse edges in ngspice.

Writes the half bridges of the Rust test as ngspice netlists with behavioural sources (channel
current, charges of the capacitances, Lauritzen-Ma diode), runs the turn-on and the turn-off and
prints the figures that the Rust test compares. It does not use jouleon-core.

    python3 tests/ngspice/double_pulse.py        # needs ngspice (tested with version 42)

Halving TMAX moves the figures by less than 1e-4 relative (`cold`, `hot`: 3e-5), their own
error (E_rec of `hemt`, 1e-10 J: 4e-3).
(RELTOL = 1e-5 or TMAX = 5 ps can end with "timestep too small": the voltage of a node between two
inductances is L*di/dt, whose round-off grows with 1/h^2.)
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

T_EDGE = 5e-9
T_LEAD = 20e-9  # before the gate command
TMAX, RELTOL = 2e-11, 1e-4

# The 40 mOhm device with body diode at 25 degC. Channel: alpha-power law, K_v from R_ON at V_ON.
# Capacitances: C_GS constant; C_GD and C_DS linear in v from v = 0 to V1, then constant.
COLD = dict(
    V_BUS=400.0, I_LOAD=30.0, V_ON=15.0, V_OFF=-4.0,
    R_G_ON=12.0, R_G_OFF=12.0,  # external plus internal
    L_D=3e-9, L_S=5e-9, L_G=4e-9, KELVIN=True, L_LOOP=12e-9, R_LOOP=0.1,
    VTH=5.0, K=6.0, ALPHA=1.6, LAM=0.003, SIGMA=0.0, SMOOTH=0.2, R_ON=0.040,
    CGS=2.0e-9, CGD0=0.4e-9, CGD1=0.02e-9, V1GD=60.0, CDS0=1.5e-9, CDS1=0.15e-9, V1DS=100.0,
    WINDOW=400e-9, C_LOAD=0.0, BODY=True, VF0=2.5, RF=0.02, SD=0.05, TAU=20e-9, TM=12e-9,
)  # fmt: skip
# The same at 150 degC with the temperature laws of the model written out: V_th - 8 mV/K,
# k ~ (T/298.15 K)^-0.5, R_DS(on) + 0.5 %/K, V_F0 - 2 mV/K.
HOT = COLD | dict(VTH=4.0, K=6.0 * (423.15 / 298.15) ** -0.5, R_ON=0.065, VF0=2.25)
# GaN-like HEMT without body diode, common source inductance, different gate resistances. (With
# R_G_OFF = 3 Ohm the reverse conducting device oscillates for ever.)
HEMT = COLD | dict(
    I_LOAD=15.0, V_ON=6.0, V_OFF=-3.0, R_G_ON=11.0, R_G_OFF=5.0,
    L_D=1e-9, L_S=0.2e-9, L_G=1e-9, KELVIN=False, L_LOOP=4e-9,
    VTH=1.8, K=12.0, ALPHA=1.4, LAM=0.002, SMOOTH=0.1, R_ON=0.050,
    CGS=0.25e-9, CGD0=0.04e-9, CGD1=0.002e-9, V1GD=50.0, CDS0=0.3e-9, CDS1=0.06e-9, V1DS=150.0,
    BODY=False,
)  # fmt: skip


# Threshold that falls with V_DS by 4 mV/V.
DIBL = COLD | dict(SIGMA=0.004)
# Fast edges, where the ringing has a large part of the loss, damped enough to end in the window.
FAST = COLD | dict(R_G_ON=3.0, R_G_OFF=3.0, R_LOOP=0.5, WINDOW=1.5e-6)
FAST48 = FAST | dict(V_BUS=48.0)
# A capacitance at the switching node: the current of the turn-off is gone long before the load
# current has charged the node.
# (With TMAX, RELTOL its turn-off ends with "timestep too small"; 4e-11, 1e-4 and 2e-11, 1e-3 give
# the same total within 2e-3.)
NODE = COLD | dict(C_LOAD=10e-9, R_LOOP=0.5, WINDOW=1.5e-6, STEP=(3e-11, 3e-4))
# A body diode with a long recovery.
SLOW = COLD | dict(TAU=100e-9, TM=60e-9, WINDOW=1.5e-6)
SLOWER = COLD | dict(TAU=1e-6, TM=0.6e-6, WINDOW=5e-6, STEP=(5e-11, 1e-4))


def overdrive(c, v_ds=0.0):
    return c.SMOOTH * math.log(1 + math.exp((c.V_ON + c.SIGMA * v_ds - c.VTH) / c.SMOOTH))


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


def mosfet(c, n, d, g, s):
    """Chip of a MOSFET with nodes d, g, s."""

    def forward(vgs, vds):
        vov = f"({vgs}+{c.SIGMA!r}*({vds})-{c.VTH!r})"
        ov = f"({c.SMOOTH!r}*ln(1+exp(min({vov}/{c.SMOOTH!r},80))+1e-26))"
        sat = f"({c.K!r}*pow({ov},{c.ALPHA!r}))"
        x = f"min(({vds})/({c.KV!r}*pow({ov},{c.ALPHA / 2!r})),1)"
        return f"{sat}*{x}*(2-{x})*(1+{c.LAM!r}*({vds}))"

    vgs, vds, vgd = f"v({g},{s})", f"v({d},{s})", f"v({g},{d})"
    chip = f"""
Bch{n} {d} {s} i = {vds} >= 0 ? {forward(vgs, vds)} : -({forward(vgd, f'v({s},{d})')})
Cgs{n} {g} {s} {c.CGS!r}
{charge_branch(f"gd{n}", d, g, charge(f"v({d},{g})", c.CGD0, c.CGD1, c.V1GD))}
{charge_branch(f"ds{n}", d, s, charge(vds, c.CDS0, c.CDS1, c.V1DS))}
"""
    if not c.BODY:
        return chip + f"Bbd{n} {s} {d} i = 0*{vds}\n"
    qe = (
        f"{(c.TAU + c.TM) * c.SD / c.RF!r}"
        f"*ln(1+exp(min((v({s},{d})-{c.VF0!r})/{c.SD!r},400)))"
    )
    return f"""{chip}
* stored charge q_M in nC as the voltage of qm{n}; dq_M/dt = i - q_M/tau
Bbd{n} {s} {d} i = ({qe} - 1e-9*v(qm{n}))/{c.TM!r}
Cqm{n} qm{n} 0 1n
Bqm{n} 0 qm{n} i = ({qe} - 1e-9*v(qm{n}))/{c.TM!r} - 1e-9*v(qm{n})/{c.TAU!r}
"""


def netlist(c, on, out):
    a, b = (c.V_OFF, c.V_ON) if on else (c.V_ON, c.V_OFF)
    # The driver returns to the chip (Kelvin source) or to the source terminal.
    ref1, ref2 = ("s1", "s2") if c.KELVIN else ("0", "sw")
    t0 = T_LEAD
    t_max, rel_tol = getattr(c, "STEP", (TMAX, RELTOL))
    return f"""double pulse, turn-{'on' if on else 'off'}
Vbus bus 0 {c.V_BUS}
Iload bus sw {c.I_LOAD}
{f"Cload bus sw {c.C_LOAD}" if c.C_LOAD else "* no capacitance of the load"}
Rloop bus m {c.R_LOOP}
Lloop m p {c.L_LOOP}
* tested device (low side)
Ld1 sw d1 {c.L_D}
Ls1 s1 0 {c.L_S}
Vg1 a1 {ref1} PWL(0 {a} {t0} {a} {t0 + T_EDGE} {b})
Rg1 a1 b1 {c.R_G_ON if on else c.R_G_OFF}
Lg1 b1 g1 {c.L_G}
{mosfet(c, 1, 'd1', 'g1', 's1')}
* freewheeling device (high side), gate held off
Ld2 p d2 {c.L_D}
Ls2 s2 sw {c.L_S}
Vg2 a2 {ref2} {c.V_OFF}
Rg2 a2 b2 {c.R_G_OFF}
Lg2 b2 g2 {c.L_G}
{mosfet(c, 2, 'd2', 'g2', 's2')}
.options reltol={rel_tol} abstol=1e-6 vntol=1e-4 chgtol=1e-14 method=gear itl4=100
.save all @bch1[i] @bbd1[i] @bch2[i] @bbd2[i]
.control
set wr_singlescale
set numdgt=12
tran 1e-10 {t0 + c.WINDOW} 0 {t_max}
wrdata {out} v(d1,s1) v(g1,s1) i(Ld1) v(d2,s2) i(Ld2) v(g2,s2) @bch1[i] @bbd1[i] @bch2[i] @bbd2[i]
quit
.endc
.end
"""


def run(c, on):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.txt"
        cir = Path(tmp) / "dp.cir"
        cir.write_text(netlist(c, on, out))
        p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True)
        if not out.exists():
            raise SystemExit(p.stdout + p.stderr)
        rows = [[float(x) for x in line.split()] for line in out.read_text().splitlines()]
    if rows[-1][0] < 0.999 * (T_LEAD + c.WINDOW):
        raise SystemExit(p.stdout + p.stderr)
    cols = [list(x) for x in zip(*rows)]
    t = [x - T_LEAD for x in cols[0]]
    vds1, vgs1, i1, vds2, i2, vgs2, ch1, bd1, ch2, bd2 = cols[1:]
    heat = lambda v, ch, bd: [v * (a - b) for v, a, b in zip(v, ch, bd)]
    return SimpleNamespace(
        t=t, vds=vds1, vgs=vgs1, i=i1, vds2=vds2, i2=i2, vgs2=vgs2,
        power=[x * y for x, y in zip(vds1, i1)],
        heat=heat(vds1, ch1, bd1), heat2=heat(vds2, ch2, bd2),
    )  # fmt: skip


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


def on_state_voltage(c):
    """V_DS at V_ON and I_LOAD: bisection of the channel equation below saturation."""
    lo, hi = 0.0, c.KV * overdrive(c) ** (c.ALPHA / 2)
    for _ in range(100):
        v = 0.5 * (lo + hi)
        ov = overdrive(c, v)
        v_sat = c.KV * ov ** (c.ALPHA / 2)
        i = c.K * ov**c.ALPHA * v / v_sat * (2 - v / v_sat) * (1 + c.LAM * v)
        lo, hi = (v, hi) if i < c.I_LOAD else (lo, v)
    return lo


def case(name, values):
    c = SimpleNamespace(**values)
    ov = overdrive(c)
    # Slope 2*I_sat/V_DSsat at V_DS = 0 is 1/R_ON.
    c.KV = 2 * c.K * ov**c.ALPHA * c.R_ON / ov ** (c.ALPHA / 2)
    v_on = on_state_voltage(c)
    low, high = (v_on + x * (c.V_BUS - v_on) for x in (0.1, 0.9))
    swing = c.V_ON - c.V_OFF
    r = run(c, True)
    a = cross(r.t, r.vgs, 0, c.V_OFF + 0.1 * swing, True)
    b = cross(r.t, r.vds, a, v_on + 0.02 * c.V_BUS, False)
    v90 = cross(r.t, r.vds, 0, high, False)
    v10 = cross(r.t, r.vds, v90, low, False)
    t_rec = cross(r.t, r.i2, 0, 0.0, True)
    print(f"{name}: turn-on")
    print(f"  energy {integral(r.t, r.power, a, b):.5e} J, heat {integral(r.t, r.heat, a, b):.5e} J")
    print(f"  t_start {a:.5e} s, t_end {b:.5e} s")
    print(f"  dv_dt {0.8 * (c.V_BUS - v_on) / (v10 - v90):.5e} V/s, i_d_peak {max(r.i):.4f} A")
    print(f"  freewheel: v_peak {max(r.vds2):.3f} V, v_gs_peak {max(r.vgs2):.4f} V")
    print(f"  e_rec {integral(r.t, r.heat2, t_rec, r.t[-1]):.5e} J")
    # Loss of the whole edge: heat of both devices and the loop resistance, less the static loss.
    end = r.t[-1]
    loop = [c.R_LOOP * i * i for i in r.i2]
    total = integral(r.t, r.heat, a, end) - v_on * c.I_LOAD * (end - b)
    total += integral(r.t, r.heat2, t_rec, end) + integral(r.t, loop, t_rec, end)
    print(f"  total {total:.5e} J")
    r = run(c, False)
    a = cross(r.t, r.vgs, 0, c.V_OFF + 0.9 * swing, False)
    v10 = cross(r.t, r.vds, 0, low, True)
    v90 = cross(r.t, r.vds, v10, high, True)
    b = cross(r.t, r.i, v90, 0.02 * c.I_LOAD, False)
    print(f"{name}: turn-off")
    print(f"  energy {integral(r.t, r.power, a, b):.5e} J, heat {integral(r.t, r.heat, a, b):.5e} J")
    print(f"  t_start {a:.5e} s, t_end {b:.5e} s")
    print(f"  dv_dt {0.8 * (c.V_BUS - v_on) / (v90 - v10):.5e} V/s, v_ds_peak {max(r.vds):.3f} V")
    if c.BODY:
        # The freewheeling device conducts from here on: static loss from then only.
        s = next(t for t, v in zip(r.t, r.vds2) if t >= b and v <= 0)
        print(f"  node arrives {s:.5e} s")
        static = c.I_LOAD * (c.VF0 + c.RF * c.I_LOAD) + c.R_LOOP * c.I_LOAD**2
        rest = [
            p + c.R_LOOP * i * i - (static if t >= s else 0.0)
            for t, p, i in zip(r.t, r.heat2, r.i2)
        ]
        total = integral(r.t, r.heat, a, r.t[-1]) + integral(r.t, rest, b, r.t[-1])
        print(f"  total {total:.5e} J")


if __name__ == "__main__":
    cases = {"cold": COLD, "hot": HOT, "hemt": HEMT, "dibl": DIBL, "fast": FAST, "fast48": FAST48, "node": NODE, "slow": SLOW, "slower": SLOWER}
    for n in sys.argv[1:] or cases:
        case(n, cases[n])
