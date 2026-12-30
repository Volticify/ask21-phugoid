"""Experiment 12b: how much does "sustained looping" depend on the force model?

In Experiment 12, with soft pitch (Ω ≲ 12), a glider that started at 35 m/s or
more never settled into equilibrium. This behaviour may come from the plate lift
after stall (C_L ≈ sin 2α at large angles). Here the same scan is repeated with
five different assumptions:

  nominal         : the model of Experiment 12 (ζ = 0.5)
  plate lift ×0.5 : after stall the lift is halved
  plate lift 0    : no lift at all after stall
  ζ = 0.3, ζ = 0.8: less / more pitch damping

Measured: for each Ω, how many of 41 initial speeds between 35 and 75 m/s lead
to sustained looping.
"""

import sys
import time
from multiprocessing import Pool

import numpy as np

from common import INK_2, V_T, plt, save, setup_style
from model_pitch import UNDECIDED, SUSTAINED, Aero, outcome

V0S = np.arange(35.0, 75.01, 1.0)
OMEGAS = [4, 6, 8, 10, 12, 15, 20, 30]
VARIANTS = [
    ("nominal (ζ = 0.5)", 0.5, {}),
    ("plate lift ×0.5", 0.5, {"fp_lift": 0.5}),
    ("plate lift 0", 0.5, {"fp_lift": 0.0}),
    ("ζ = 0.3", 0.3, {}),
    ("ζ = 0.8", 0.8, {}),
]
COLORS = ["#0b0b0b", "#8f8f8f", "#e08a1e", "#3d7a4b", "#b3151b"]
MARKERS = ["o", "s", "^", "D", "v"]


def _cell(args):
    vi, om, v0 = args
    _, zeta, kw = VARIANTS[vi]
    return outcome(v0, om, zeta, Aero(**kw), V_T)


def draw(frac):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for vi, (label, _, _) in enumerate(VARIANTS):
        ax.plot(OMEGAS, 100 * frac[vi], color=COLORS[vi], marker=MARKERS[vi], label=label)
    ax.set_xscale("log")
    ax.set_xticks(OMEGAS)
    ax.set_xticklabels([str(o) for o in OMEGAS])
    ax.set_xlabel("Pitch stiffness Ω   (start: $\\theta_0$ = 0, $v_0$ = 35–75 m/s, 41 speeds)")
    ax.set_ylabel("starts with sustained looping (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Under which assumptions does sustained looping survive?")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "exp12b_sustained_looping.png")


def main():
    if "--plot-only" in sys.argv:
        setup_style()
        d = np.load(save.__globals__["FIGURES"] / "exp12b_data.npz")
        draw(np.mean(d["res"] == SUSTAINED, axis=2))
        return 0
    setup_style()
    t0 = time.time()
    jobs = [(vi, float(om), float(v)) for vi in range(len(VARIANTS)) for om in OMEGAS for v in V0S]
    with Pool(16) as pool:
        flat = pool.map(_cell, jobs, chunksize=4)
    res = np.array(flat).reshape(len(VARIANTS), len(OMEGAS), len(V0S))
    print("=" * 72)
    print("Experiment 12b: sustained looping, count out of 41 initial speeds (35–75 m/s)")
    print("  variant                    " + "".join(f"  Ω={om:<4d}" for om in OMEGAS))
    frac = np.zeros((len(VARIANTS), len(OMEGAS)))
    for vi, (label, _, _) in enumerate(VARIANTS):
        cells = []
        for oi in range(len(OMEGAS)):
            row = res[vi, oi]
            s = int(np.sum(row == SUSTAINED))
            b = int(np.sum(row == UNDECIDED))
            frac[vi, oi] = s / len(V0S)
            cells.append(f"{s:3d}" + (f"+{b}?" if b else "   "))
        print(f"  {label:26s}" + "".join(f"  {c:6s}" for c in cells))
    print("  (+n? : number of starts not settled at the end of the run)")
    np.savez(save.__globals__["FIGURES"] / "exp12b_data.npz", res=res, v0=V0S, omegas=np.array(OMEGAS))

    draw(frac)
    print(f"\ntime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
