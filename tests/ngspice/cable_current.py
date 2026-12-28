#!/usr/bin/env python3
"""Independent reference for tests/emc_source_current.rs: common-mode current of a supply cable
between the artificial networks and the half bridge of conducted_emission.py, 30 MHz to 300 MHz.

The cable is two ideal transmission lines of ngspice, one per mode, coupled to the two wires by controlled
sources. From the common-mode voltage and current at the converter the equations of the line give the
current at every place. The readings are the largest envelope behind the filter of the receiver: a
Gaussian of 120 kHz at -6 dB. It does not use jouleon-core.

    python3 tests/ngspice/cable_current.py LENGTH [TMAX in s] [PERIODS] [bare]   # needs ngspice (version 42)

With "bare" the bridge has no capacitors to the reference, so that the whole cable oscillates with the
switching node.
"""
import cmath
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from conducted_emission import T, T_DEAD, device, network, period, phasor
from double_pulse import COLD, overdrive

C_0 = 299792458.0
HEIGHT, RADIUS, SPACING = 0.05, 0.892e-3, 3.4e-3
# Inductances per metre of two wires over a plane, and the impedances of the modes.
L_S = 2e-7 * math.log(2 * HEIGHT / RADIUS)
L_M = 2e-7 * math.log(math.hypot(SPACING, 2 * HEIGHT) / SPACING)
Z_C, Z_D = C_0 * (L_S + L_M) / 2, 2 * C_0 * (L_S - L_M)
# Tuned frequencies in Hz.
TUNED = [30e6, 40e6, 50e6, 60e6, 70e6, 85e6, 100e6, 120e6, 150e6, 180e6, 200e6, 250e6, 300e6]


def cable(a, b, length):
    """The cable between the nodes a and b (two each), positive currents from a to b."""
    out = ""
    for end, nodes, sign in (("a", a, 1), ("b", b, -1)):
        # v_1 = V_c + V_d/2, v_2 = V_c - V_d/2; I_c = i_1 + i_2, I_d = (i_1 - i_2)/2.
        for k, (n, s) in enumerate(zip(nodes, (1, -1)), 1):
            out += f"""
Ec{end}{k} {n} e{end}{k} c{end} 0 1
Ed{end}{k} e{end}{k} j{end}{k} d{end} 0 {0.5 * s}
Vi{end}{k} j{end}{k} 0 0
Fc{end}{k} 0 c{end} Vi{end}{k} 1
Fd{end}{k} 0 d{end} Vi{end}{k} {0.5 * s}"""
    # Without REL and ABS the lines set break points at which the step falls to zero.
    delay = length / C_0
    return out + f"""
Tc ca 0 cb 0 Z0={Z_C} TD={delay} REL=1e6 ABS=1e6 IC=0,0,0,0
Td da 0 db 0 Z0={Z_D} TD={delay} REL=1e6 ABS=1e6 IC=392,7.5,392,-7.5
"""


def netlist(c, out, length, t_max, periods, bare):
    y = "" if bare else "Cyp p1 0 4.7n ic=196\nCyn n1 0 4.7n ic=-196\n"
    return f"""common-mode current of a supply cable
Vs q n0 400
Rs q p0 1
{network('p', 'p0', 'f1', 196)}
{network('n', 'n0', 'f2', -196)}
{cable(('f1', 'f2'), ('p1', 'n1'), length)}
Cx p1 x1 10u ic=392
Rx x1 x2 5m
Lx x2 n1 20n
Cd p1 y1 1u ic=392
Rd y1 y2 20m
Ld y2 n1 10n
{y}{device(c, 1, 'p1', 'sw', T_DEAD, T / 2)}
{device(c, 2, 'sw', 'n1', T / 2 + T_DEAD, T)}
Cpar sw 0 100p ic=-196
Iload sw n1 15
.options reltol=1e-4 abstol=1e-6 vntol=1e-5 chgtol=1e-14 method=gear itl4=100
.save v(cb) i(Vib1) i(Vib2) i(Ld)
.control
set wr_singlescale
set numdgt=12
tran 1e-9 {periods * T} {(periods - 2) * T} {t_max} uic
wrdata {out} v(cb) i(Vib1) i(Vib2) i(Ld)
quit
.endc
.end
"""


def reading(lines, f):
    """Largest envelope in A (RMS) of the harmonics `lines` {k: RMS phasor} behind the filter tuned to f."""
    near = {k: z * 2 ** -(((k / T - f) / 60e3) ** 2) for k, z in lines.items() if abs(k / T - f) < 250e3}
    n = 400
    return max(abs(sum(z * cmath.exp(2j * math.pi * k * i / n) for k, z in near.items())) for i in range(n))


def main():
    args = [a for a in sys.argv[1:] if a != "bare"]
    length = float(args[0])
    t_max = float(args[1]) if len(args) > 1 else 5e-11
    periods = int(args[2]) if len(args) > 2 else 11
    c = SimpleNamespace(**COLD)
    ov = overdrive(c)
    c.KV = 2 * c.K * ov**c.ALPHA * c.R_ON / ov ** (c.ALPHA / 2)
    with tempfile.TemporaryDirectory() as tmp:
        out, cir = Path(tmp) / "out.txt", Path(tmp) / "cable.cir"
        cir.write_text(netlist(c, out, length, t_max, periods, "bare" in sys.argv))
        p = subprocess.run(["ngspice", "-b", str(cir)], capture_output=True, text=True)
        if not out.exists():
            raise SystemExit(p.stdout + p.stderr)
        rows = [[float(x) for x in line.split()] for line in out.read_text().splitlines()]
    end = periods * T
    if rows[-1][0] < 0.9999 * end:
        raise SystemExit(p.stdout + p.stderr)
    t, v, i_1, i_2, i_loop = (list(x) for x in zip(*rows))
    # The sources Vib count from the line's end to its inside: the current into the converter is negative.
    i = [-(a + b) for a, b in zip(i_1, i_2)]
    ks = sorted({k for f in TUNED for k in range(math.ceil((f - 250e3) * T), math.floor((f + 250e3) * T) + 1)})
    print(f"// Z_cm = {Z_C:.2f} ohm, Z_dm = {Z_D:.2f} ohm")
    tables = []
    for a in (end - 2 * T, end - T * (1 + 1e-9)):
        lines = []
        for y in (v, i, i_loop):
            tp, yp = period(t, y, a)
            lines.append({k: phasor(tp, yp, k) for k in ks})
        table = []
        for f in TUNED:
            best = (0, 0)
            for n in range(25):
                d = length * n / 24  # from the converter
                at = {}
                for k in ks:
                    x = 2 * math.pi * k / T * d / C_0
                    at[k] = lines[1][k] * math.cos(x) + 1j * lines[0][k] / Z_C * math.sin(x)
                best = max(best, (reading(at, f), length - d))
            db = lambda z: 20 * math.log10(z / 1e-6)
            table.append((f, db(best[0]), best[1], db(reading(lines[2], f))))
        tables.append(table)
    print("// tuned frequency in Hz, common-mode current in dBuA, its place in m, current of Ld in dBuA")
    for f, a, x, b in tables[1]:
        print(f"({f:.0f}.0, {a:.2f}, {x:.3f}, {b:.2f}),")
    change = max(abs(a[j] - b[j]) for a, b in zip(*tables) for j in (1, 3))
    print(f"// largest change from the period before: {change:.3f} dB")


if __name__ == "__main__":
    main()
