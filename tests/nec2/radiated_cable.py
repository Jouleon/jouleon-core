#!/usr/bin/env python3
"""Cable on the bench at 1 m with NEC-2 (jouleon/jouleon#453): current distribution and finite plane.

`emc::radiated` assumes the current along the cable (standing wave of a line without losses) and
calculates the plane of the bench as endless or absent. NEC-2 solves the currents of thin wires and
checks both assumptions:

1. wire of 1.5 m, 50 mm over an ideal endless plane, fed at one end against the plane, the other end
   on the plane ("low") or free ("open");
2. the same with 1.6 m over a plane of 2.4 m x 1 m made of a wire grid with 0.1 m, 0.9 m above the metal
   floor, bonded to it at the back; the cable runs 100 mm behind the front edge.

Printed is the larger one of the horizontal and the vertical field at 1 m, 0.1 m above the plane, per
largest current of the cable, in dB(Ohm/m). Needs the external program nec2c (GPL; only called here, never part of
Jouleon). Values of jouleon-core come from `cable_transfer` with `AntennaSetup::BENCH_1_M`.

    python3 tests/nec2/radiated_cable.py
"""

import math
import subprocess
import tempfile
from pathlib import Path

FREQUENCIES = (30, 50, 75, 100, 150, 200, 300)  # MHz


def solve(cards, cable_tags):
    """Runs NEC-2: larger field component at the point of the NE card per largest cable current."""
    with tempfile.TemporaryDirectory() as folder:
        source, result = Path(folder, "in.nec"), Path(folder, "out.txt")
        source.write_text("\n".join(cards) + "\n")
        subprocess.run(["nec2c", f"-i{source}", f"-o{result}"], check=True)
        text = result.read_text()
    largest = 0.0
    for line in text.split("CURRENTS AND LOCATION")[1].split("NEAR ELECTRIC FIELDS")[0].split("\n"):
        p = line.split()
        if len(p) >= 10 and p[0].isdigit() and p[1] in cable_tags:
            largest = max(largest, float(p[8]))
    for line in text.split("NEAR ELECTRIC FIELDS")[1].split("\n"):
        try:
            v = [float(x) for x in line.split()]
        except ValueError:
            continue
        if len(v) == 9:
            return 20 * math.log10(max(v[3], v[7]) / largest)
    raise RuntimeError("no field in the output of nec2c")


def tail(f, z):
    return ["GE 1", "GN 1", "EX 0 1 1 0 1 0", f"FR 0 1 0 0 {f} 0", f"NE 0 1 1 1 0 1 {z} 0 0 0", "XQ", "EN"]


def endless_plane(length, end, f, h=0.05, radius=0.001):
    a, b = -length / 2, length / 2
    n = max(15, int(length * f / 300 * 40) | 1)
    cards = ["CE", f"GW 1 3 {a} 0 0 {a} 0 {h} {radius}", f"GW 2 {n} {a} 0 {h} {b} 0 {h} {radius}"]
    if end == "low":
        cards.append(f"GW 3 3 {b} 0 {h} {b} 0 0 {radius}")
    return solve(cards + tail(f, 0.1), "123")


def wire_grid_plane(length, end, f, h=0.05, width=2.4, depth=1.0, step=0.1, height=0.9):
    r = 0.6 * step / (2 * math.pi)
    back = 0.1 - depth
    xs = [round(-width / 2 + i * step, 4) for i in range(round(width / step) + 1)]
    ys = [round(back + i * step, 4) for i in range(round(depth / step) + 1)]
    cards = ["CE"]
    cards += [f"GW 9 1 {a} {y} {height} {b} {y} {height} {r}" for y in ys for a, b in zip(xs, xs[1:])]
    cards += [f"GW 9 1 {x} {a} {height} {x} {b} {height} {r}" for x in xs for a, b in zip(ys, ys[1:])]
    cards += [f"GW 8 9 {x} {back} 0 {x} {back} {height} {r}" for x in xs[::3]]
    a, b, top = -length / 2, length / 2, height + h
    cards.append(f"GW 1 2 {a} 0 {height} {a} 0 {top} 0.002")
    cards.append(f"GW 2 {round(length / 0.05)} {a} 0 {top} {b} 0 {top} 0.002")
    if end == "low":
        cards.append(f"GW 3 2 {b} 0 {top} {b} 0 {height} 0.002")
    return solve(cards + tail(f, height + 0.1), "123")


if __name__ == "__main__":
    print("MHz:", *FREQUENCIES)
    for end in ("low", "open"):
        print(f"endless plane, 1.5 m, {end}:", *(f"{endless_plane(1.5, end, f):.1f}" for f in FREQUENCIES))
        print(f"wire grid, 1.6 m, {end}:", *(f"{wire_grid_plane(1.6, end, f):.1f}" for f in FREQUENCIES))
