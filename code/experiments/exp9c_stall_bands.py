"""Experiment 9c: stall bands.

For a glider that starts at theta0 = 0 with speed v0, the minimum speed at the apexes (w_y from positive to
negative) during the flight, v_min(v0), is computed. At each loop boundary v_min falls to zero. A real glider
stalls below its stall speed v_s; the band where the model (constant L/D) is not valid is the range of v0 with
v_min < v_s. v_s is left as a parameter (10, 15, 20 m/s are example values); the value for the ASK 21 is not
used here.
Output: figures/exp9c_stall_bands.png and a table of the bands on the screen.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

ROOT_DIR = Path(__file__).resolve().parent.parent
VT, G, LD = 25.0, 9.81, 34.0
EPS = 1.0 / LD
TU = VT / G
BOUNDS = [44.98834407, 49.06324976, 54.18836348, 60.7358, 69.08]  # Experiments 9 and 11b
VS = [10.0, 15.0, 20.0]


def f(t, w):
    x, y = w
    r = np.hypot(x, y)
    return [-r * (y + EPS * x), -1.0 + r * (x - EPS * y)]


def apex(t, w):
    return w[1]


apex.direction = -1


def vmin(v0):
    sol = solve_ivp(f, (0, 60 / TU), [v0 / VT, 0.0], method="DOP853", rtol=1e-10, atol=1e-12, events=apex)
    ev = sol.y_events[0]
    return VT * min(np.hypot(e[0], e[1]) for e in ev) if len(ev) else np.nan


def main():
    v0 = np.round(np.arange(30.0, 80.0001, 0.05), 4)
    vm = np.array([vmin(v) for v in v0])
    np.savez(ROOT_DIR / "figures" / "exp9c_data.npz", v0=v0, vmin=vm)
    print(f"L/D = {LD:.0f}, θ0 = 0, v0 = 30–80 m/s ({len(v0)} starts)")
    for vs in VS:
        worst_ = vm < vs
        ratio_ = worst_[(v0 >= 43.3)].mean()
        # band around the first boundary
        i0 = np.argmin(np.abs(v0 - BOUNDS[0]))
        lo = i0
        while lo > 0 and worst_[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(v0) - 1 and worst_[hi + 1]:
            hi += 1
        print(f"  v_s = {vs:4.1f} m/s: band of the first boundary {v0[lo]:.2f}–{v0[hi]:.2f} m/s{' (end of the scan)' if hi == len(v0) - 1 else ''}; "
              f"v_min < v_s for {100 * ratio_:.0f}% of the v0 above √3·v_t")
    near = (np.abs(v0 - BOUNDS[0]) < 0.3) & (np.abs(v0 - BOUNDS[0]) > 0.02)
    k = np.median(vm[near] / np.abs(v0[near] - BOUNDS[0]))
    print(f"  near the first boundary v_min ≈ {k:.3f}·|v0 − v_b|")

    fig, s = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    s.plot(v0, vm, color="#b3151b", lw=1.4, label="smallest apex speed")
    for vb in BOUNDS:
        s.axvline(vb, color="#6f6f6f", lw=0.9, ls=":")
    s.plot([], [], color="#6f6f6f", lw=0.9, ls=":", label="loop boundaries")
    for vs, shade in zip(VS, ["0.25", "0.45", "0.65"]):
        s.axhline(vs, color=shade, lw=0.9, ls="--")
        s.text(80.4, vs, f"$v_s$ = {vs:.0f}", va="center", fontsize=8.5, color="0.3")
    s.set_xlim(30, 80)
    s.set_ylim(0, 30)
    s.set_xlabel("initial speed $v_0$ (m/s), horizontal start")
    s.set_ylabel("smallest apex speed (m/s)")
    s.set_title("At each loop boundary the glider almost stops at the apex; dashed lines are example stall speeds",
                loc="left", fontsize=10.5)
    s.legend(frameon=False, fontsize=9, loc="upper left")
    s.grid(alpha=0.25)
    out = ROOT_DIR / "figures" / "exp9c_stall_bands.png"
    fig.savefig(out, dpi=170)
    print("figure:", out.relative_to(ROOT_DIR))


if __name__ == "__main__":
    main()
