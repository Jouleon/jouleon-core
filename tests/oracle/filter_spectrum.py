"""Levels of a half bridge behind an EMC filter: exact periodic steady state, without Jouleon.

The circuit is piecewise linear with two intervals per period. A nodal analysis gives the state
equations x' = A x + B of each interval, matrix exponentials the periodic start state, and the
Fourier integrals of the exponentials are taken in closed form. The permeability of the choke,
mu = mu_i/(1 + jf/f_r), is exactly a resistor 2 pi f_r L_m in parallel with L_m.

Prints the table WANT of tests/emc_filter_spectrum.rs. Needs NumPy and SciPy:

    python3 tests/oracle/filter_spectrum.py
"""

import numpy as np
from scipy.linalg import expm

F_SW, DUTY = 100e3, 0.43


class Circuit:
    def __init__(self):
        self.nodes = {"0": 0}
        self.resistors, self.capacitors, self.inductors = [], [], []
        self.voltages, self.currents, self.switches, self.chokes = [], [], [], []

    def node(self, name):
        return self.nodes.setdefault(name, len(self.nodes))

    def resistor(self, a, b, r):
        self.resistors.append((self.node(a), self.node(b), r))

    def capacitor(self, a, b, c):
        self.capacitors.append((self.node(a), self.node(b), c))

    def inductor(self, a, b, l):
        self.inductors.append((self.node(a), self.node(b), l))
        return len(self.inductors) - 1

    def voltage(self, a, b, v):
        self.voltages.append((self.node(a), self.node(b), v, None))

    def current(self, a, b, i):
        self.currents.append((self.node(a), self.node(b), i))

    def switch(self, a, b, r_on, r_off, on):
        self.switches.append((self.node(a), self.node(b), r_on, r_off, on))

    def choke(self, lines, l_m, l_leak, r, r_p):
        """Two windings, each r and l_leak in series with the common voltage of L_m || r_p."""
        k = len(self.chokes)
        windings = []
        for j, (a, b) in enumerate(lines):
            x, m = f"choke{k}.{j}.x", f"choke{k}.{j}.m"
            self.resistor(a, x, r)
            windings.append(self.inductor(x, m, l_leak))
            self.voltages.append((self.node(m), self.node(b), 0.0, k))
        self.chokes.append((windings, l_m, r_p))

    def equations(self, interval):
        """A, B and the node voltages as rows over [x, 1]. x: capacitor voltages, inductor
        currents, magnetizing currents."""
        n_c, n_l = len(self.capacitors), len(self.inductors)
        n_x = n_c + n_l + len(self.chokes)
        n, n_v = len(self.nodes), n_c + len(self.voltages)
        m = np.zeros((n + n_v, n + n_v))
        rhs = np.zeros((n + n_v, n_x + 1))
        conductances = [(a, b, 1 / r) for a, b, r in self.resistors]
        for a, b, r_on, r_off, on in self.switches:
            conductances.append((a, b, 1 / (r_on if on[interval] else r_off)))
        for a, b, g in conductances:
            m[a, a] += g
            m[b, b] += g
            m[a, b] -= g
            m[b, a] -= g
        fixed = [(a, b) for a, b, _ in self.capacitors] + [v[:2] for v in self.voltages]
        for q, (a, b) in enumerate(fixed, start=n):
            m[a, q] += 1
            m[b, q] -= 1
            m[q, a] += 1
            m[q, b] -= 1
        for j in range(n_c):
            rhs[n + j, j] = 1
        for j, (_, _, v, k) in enumerate(self.voltages):
            row = rhs[n + n_c + j]
            if k is None:
                row[n_x] = v
            else:
                # v = r_p (i_1 + i_2 - i_m)
                windings, _, r_p = self.chokes[k]
                for w in windings:
                    row[n_c + w] += r_p
                row[n_c + n_l + k] -= r_p
        for j, (a, b, _) in enumerate(self.inductors):
            rhs[a, n_c + j] -= 1
            rhs[b, n_c + j] += 1
        for a, b, i in self.currents:
            rhs[a, n_x] -= i
            rhs[b, n_x] += i
        m = np.delete(np.delete(m, 0, 0), 0, 1)
        solution = np.linalg.solve(m, np.delete(rhs, 0, 0))
        solution = np.vstack([np.zeros((1, n_x + 1)), solution])
        d = np.zeros((n_x, n_x + 1))
        for j, (_, _, c) in enumerate(self.capacitors):
            d[j] = solution[n + j] / c
        for j, (a, b, l) in enumerate(self.inductors):
            d[n_c + j] = (solution[a] - solution[b]) / l
        for k, (windings, l_m, r_p) in enumerate(self.chokes):
            row = d[n_c + n_l + k]
            for w in windings:
                row[n_c + w] += r_p / l_m
            row[n_c + n_l + k] -= r_p / l_m
        return d[:, :-1], d[:, -1], solution[:n]

    def steady_state(self, lengths):
        """Intervals (A, B, node rows, start, length, first state, last state)."""
        systems = [self.equations(k) for k in range(len(lengths))]
        n_x = len(systems[0][1])
        steps = []
        for (a, b, _), length in zip(systems, lengths):
            h = np.zeros((n_x + 1, n_x + 1))
            h[:n_x, :n_x], h[:n_x, n_x] = a, b
            steps.append(expm(h * length))
        total = np.eye(n_x + 1)
        for e in steps:
            total = e @ total
        x = np.linalg.solve(np.eye(n_x) - total[:n_x, :n_x], total[:n_x, n_x])
        out, start = [], 0.0
        for (a, b, rows), length, e in zip(systems, lengths, steps):
            end = (e @ np.append(x, 1))[:n_x]
            out.append((a, b, rows, start, length, x, end))
            x, start = end, start + length
        return out, start

    def phasor(self, state, node, k):
        """Peak phasor of the voltage of `node` at the harmonic k."""
        intervals, period = state
        w = 2 * np.pi * k / period
        total = 0j
        for a, b, rows, start, length, x_0, x_1 in intervals:
            e_0, e_1 = np.exp(-1j * w * start), np.exp(-1j * w * (start + length))
            one = (e_1 - e_0) / (-1j * w)
            x = np.linalg.solve(
                a - 1j * w * np.eye(len(a)), x_1 * e_1 - x_0 * e_0 - b * one
            )
            row = rows[self.nodes[node]]
            total += row[:-1] @ x + row[-1] * one
        return 2 * total / period


def half_bridge():
    c = Circuit()
    c.voltage("q", "n0", 400)
    c.resistor("q", "p0", 1)
    for supply, equipment, port in (("p0", "p1", "m1"), ("n0", "n1", "m2")):
        c.inductor(supply, equipment, 5e-6)
        c.capacitor(supply, "0", 1e-6)
        c.resistor(supply, "0", 1e6)
        c.capacitor(equipment, port, 1e-7)
        c.resistor(port, "0", 50)
    c.capacitor("p1", "x1", 1e-6)
    c.resistor("x1", "n1", 10e-3)
    for a, b in (("p1", "a1"), ("n1", "a2")):
        c.inductor(a, b, 10e-6)
        c.capacitor(a, b, 20e-12)
        c.resistor(a, b, 7e3)
    # Data sheet values 2.2 mH (common mode) and 22 uH (differential mode); f_r = 1 MHz.
    l_leak = 22e-6 / 2
    l_m = 2.2e-3 - l_leak
    c.choke((("a1", "k1"), ("a2", "k2")), l_m, l_leak, 5e-3, 2 * np.pi * 1e6 * l_m)
    c.capacitor("a1", "k1", 20e-12)
    c.capacitor("a2", "k2", 20e-12)
    for k in (1, 2):
        c.capacitor(f"k{k}", f"y{k}", 15e-9)
        c.resistor(f"y{k}", "0", 50e-3)
    c.capacitor("k1", "d1", 10e-6)
    c.resistor("d1", "k2", 5e-3)
    c.switch("k1", "sw", 0.04, 1e8, (True, False))
    c.switch("sw", "k2", 0.04, 1e8, (False, True))
    c.capacitor("sw", "0", 100e-12)
    c.current("sw", "k2", 15)
    return c


def main():
    c = half_bridge()
    state = c.steady_state([DUTY / F_SW, (1 - DUTY) / F_SW])

    def level(v):
        return 20 * np.log10(abs(v) / np.sqrt(2) / 1e-6)

    for k in (2, 3, 5, 7, 10, 20, 30, 45, 50, 81, 100, 103, 161, 199, 250, 300):
        v_1, v_2 = (c.phasor(state, m, k) for m in ("m1", "m2"))
        values = (level(v) for v in (v_1, v_2, (v_1 + v_2) / 2, (v_1 - v_2) / 2))
        print(f"    ({k}, [{', '.join(f'{v:.2f}' for v in values)}]),")


if __name__ == "__main__":
    main()
