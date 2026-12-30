"""Experiment 9b: drag-free limit of the spiral (links Experiment 7 and Experiment 9).

For each L/D the trajectory is integrated backwards in time from w = 0 (the spiral of Experiment 9). In the
drag-free model the same backward trajectory is the closed separatrix K = 0: z^2 = 3 cos(theta) (Experiment 7).
As L/D grows, the turns of the spiral pack onto this curve and all boundaries on the ray theta0 = 0 tend to
sqrt(3)*v_t = 43.30 m/s (to first order v_b,n = sqrt(3)*v_t + (2n-1)*c/(L/D), Experiment 11).
Output: figures/exp9b_drag_free_limit.png and the first four boundaries on the screen.
"""
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parent.parent
VT = 25.0
C_CONST = 56.769  # m/s, Experiment 11
LDS = [8, 15, 34, 100]
R = 3.4  # plot limit in units of v_t


def spiral_(eps):
    def backward(t, w):
        x, y = w
        r = np.hypot(x, y)
        return [r * (y + eps * x), 1.0 - r * (x - eps * y)]  # -f: backwards in time

    def outside(t, w):
        return np.hypot(*w) - R

    outside.terminal = True

    def axis_crossing(t, w):
        return w[1]

    sol = solve_ivp(backward, (0, 400), [0.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-13,
                    events=[outside, axis_crossing], dense_output=True, max_step=0.01)
    crossed = [(tt, VT * e[0]) for tt, e in zip(sol.t_events[1], sol.y_events[1]) if e[0] > 0]
    bnd = [v for _, v in crossed]
    t_end = crossed[3][0] if len(crossed) >= 4 else sol.t[-1]  # cut the spiral at the 4th boundary, so that the packing of the turns is visible
    return sol.y[:, sol.t <= t_end + 1e-9], bnd


def main():
    th = np.linspace(-np.pi / 2, np.pi / 2, 400)
    z = np.sqrt(np.clip(3 * np.cos(th), 0, None))
    fig, axis_ = plt.subplots(1, 4, figsize=(13, 3.9), constrained_layout=True)
    for s, ld in zip(axis_, LDS):
        w, bnd = spiral_(1.0 / ld)
        s.plot(VT * w[0], VT * w[1], color="#b3151b", lw=1.3)
        s.plot(VT * z * np.cos(th), VT * z * np.sin(th), "--", color="0.15", lw=0.9, zorder=3)
        first = bnd[:4]
        s.plot(first, np.zeros(len(first)), "o", ms=4, color="#0b0b0b")
        s.axhline(0, color="0.8", lw=0.8, zorder=0)
        s.axvline(0, color="0.8", lw=0.8, zorder=0)
        s.set_xlim(-85, 85)
        s.set_ylim(-85, 85)
        s.set_aspect("equal")
        s.set_title(f"L/D = {ld}", loc="left", fontsize=11)
        s.set_xlabel("$v_x$ (m/s)")
        estimate = [sqrt(3) * VT + (2 * n - 1) * C_CONST / ld for n in range(1, 5)]
        print(f"L/D = {ld:4d}: boundaries {np.round(first, 2)} m/s; first order {np.round(estimate, 2)}")
    axis_[0].set_ylabel("$v_y$ (m/s)")
    axis_[0].plot([], [], "--", color="0.15", lw=0.9, label="drag-free separatrix, K = 0")
    axis_[0].plot([], [], color="#b3151b", label="from w = 0 back to the 4th boundary or 85 m/s")
    axis_[0].plot([], [], "o", color="#0b0b0b", ms=4, label="boundaries up to n = 4, below 85 m/s ($\\theta_0$ = 0)")
    fig.legend(*axis_[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="outside lower center", ncols=3)
    out = ROOT_DIR / "figures" / "exp9b_drag_free_limit.png"
    fig.savefig(out, dpi=170)
    print("figure:", out.relative_to(ROOT_DIR))


if __name__ == "__main__":
    main()
