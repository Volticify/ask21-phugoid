"""Experiment 12c: which Ω and ζ of the model correspond to the short-period values of a real glider?

Source: Goraj and Przekop (2000), PW-5 glider, Archive of Mechanical Engineering 47(3).
Short-period roots in Eq. (18): s = -2.914 ± 2.291i (1/s): natural frequency 3.71 1/s,
damping ratio 0.786 (Table 1, Roskam method; 3.798 and 0.767 with STB-9702).

1. Computes the short-period (fast) eigenvalue pair from the linearisation of the pitch model about
   equilibrium, converts it to physical units (λ g / v_t) and finds the pair (Ω, ζ) that gives the
   frequency and damping of the PW-5.
2. Repeats the test of Experiment 12b with this (Ω, ζ): θ0 = 0, v0 = 35–75 m/s, 41 starts.
The analysis speed of the PW-5 is not stated clearly in the article, so the frequency is also varied by ±10%.
"""

import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve

from common import V_T
from model_pitch import SUSTAINED, UNDECIDED, Aero, make_rhs, outcome

G = 9.81
GOAL_W, GOAL_Z = 3.707, 0.786          # PW-5, Goraj and Przekop (2000), Table 1 (Roskam)
GOAL_W2, GOAL_Z2 = 3.798, 0.767        # same table, STB-9702
V0S = np.arange(35.0, 75.01, 1.0)
AERO = Aero()


def equilibrium_(om, ze, aero=AERO):
    """Straight glide equilibrium: α = α0, q = 0, dw/dτ = 0."""
    rhs = make_rhs(om, ze, aero)
    eps = 1.0 / 34.0
    g0 = -math.atan(eps)
    z0 = (1.0 + eps * eps) ** -0.25
    x0 = [z0 * math.cos(g0), z0 * math.sin(g0), aero.alpha0 + g0, 0.0]
    x = fsolve(lambda s: rhs(0.0, s), x0, xtol=1e-14)
    return x, rhs


def short_period(om, ze, aero=AERO):
    """Physical natural frequency (1/s) and damping ratio of the short-period pair."""
    x, rhs = equilibrium_(om, ze, aero)
    h = 1e-7
    J = np.empty((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        J[:, j] = (np.array(rhs(0.0, x + e)) - np.array(rhs(0.0, x - e))) / (2 * h)
    lam = np.linalg.eigvals(J) * G / V_T
    lam = lam[np.argsort(-np.abs(lam))]
    fast = lam[0]
    wn = abs(fast)
    return wn, -fast.real / wn, lam


def match_params(w_goal, z_goal):
    f = lambda p: [short_period(p[0], p[1])[0] - w_goal, short_period(p[0], p[1])[1] - z_goal]
    om, ze = fsolve(f, [w_goal * V_T / G, z_goal], xtol=1e-10)
    return om, ze


def _cell(args):
    om, ze, v0 = args
    return outcome(v0, om, ze, AERO, V_T)


def _cell_dop(args):
    om, ze, v0 = args
    return outcome(v0, om, ze, AERO, V_T, method="DOP853", rtol=1e-11)


def main():
    t0 = time.time()
    print("=" * 72)
    print("Experiment 12c: short-period values of the PW-5 in the pitch model")
    for om in (5.0, 10.0, 20.0):
        for ze in (0.3, 0.5, 0.8):
            wn, zs, _ = short_period(om, ze)
            print(f"  Ω = {om:5.1f}, ζ = {ze:.1f}: short period ω_n = {wn:6.3f} 1/s, damping {zs:.3f}")
    cases = [("PW-5, Roskam", GOAL_W, GOAL_Z), ("PW-5, STB-9702", GOAL_W2, GOAL_Z2),
             ("frequency -10%", 0.9 * GOAL_W, GOAL_Z), ("frequency +10%", 1.1 * GOAL_W, GOAL_Z)]
    matches = []
    for name_, w, z in cases:
        om, ze = match_params(w, z)
        wn, zs, lam = short_period(om, ze)
        slow = lam[2]
        print(f"  {name_:16s}: ω_n = {w:.3f}, ζ_sp = {z:.3f}  →  Ω = {om:6.3f}, ζ = {ze:.3f}"
              f"  (check {wn:.4f}, {zs:.4f}; phugoid {slow.real:+.4f} ± {abs(slow.imag):.4f}i 1/s)")
        matches.append((name_, om, ze))
    jobs = [(om, ze, float(v)) for _, om, ze in matches for v in V0S]
    with Pool(16) as pool:
        flat = pool.map(_cell, jobs, chunksize=2)
        flat_dop = pool.map(_cell_dop, jobs, chunksize=2)
    res = np.array(flat).reshape(len(matches), len(V0S))
    print("  sustained looping (θ0 = 0, v0 = 35–75 m/s, 41 starts):")
    res_dop = np.array(flat_dop).reshape(res.shape)
    for (name_, om, ze), r, r2 in zip(matches, res, res_dop):
        n = int(np.sum(r == SUSTAINED))
        other = r[(r != SUSTAINED) & (r != UNDECIDED)]
        print(f"    {name_:16s} Ω = {om:6.3f}, ζ = {ze:.3f}: {n:2d}/41 sustained looping (DOP853, rtol 1e-11: {int(np.sum(r2 == SUSTAINED)):2d}/41);"
              f" settled {len(other)} {sorted(set(int(x) for x in other))}, not settled {int(np.sum(r == UNDECIDED))}")
    np.savez(Path(__file__).resolve().parent.parent / "figures" / "exp12c_data.npz",
             res=res, omegas=[e[1] for e in matches], zetas=[e[2] for e in matches], v0s=V0S)
    print(f"  time {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":

    sys.exit(main())
