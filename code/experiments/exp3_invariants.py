"""Experiment 3: long-time conservation (no drag, 100 periods)."""

import numpy as np
import matplotlib.pyplot as plt

from common import T_THEORY, V_T, initial_state, rhs_no_drag, save, setup_style, STYLE
from methods import FIXED_STEP_METHODS, rkf45
from model import energy, invariant_k

AMPLITUDE = 0.2
N_PERIODS = 100
DT = 0.05
TOL = 1e-6


def main():
    setup_style()
    u0 = initial_state(AMPLITUDE)
    t_end = N_PERIODS * T_THEORY
    e0, k0 = energy(u0), invariant_k(u0)
    e_scale = V_T**2 / 2.0  # so that the large potential energy at y0 does not hide the error

    sols = {n: m(rhs_no_drag, (0.0, t_end), u0, DT) for n, m in FIXED_STEP_METHODS.items()}
    sols["RKF45"] = rkf45(rhs_no_drag, (0.0, t_end), u0, TOL)

    print(f"Experiment 3: A = {AMPLITUDE}, {N_PERIODS} periods, dt = {DT} s, RKF45 tol = {TOL}")
    print(f"{'method':<16}{'status':<10}{'end (s)':>10}{'max|dE|/(v_t^2/2)':>19}{'max|dK/K0|':>13}{'f calls':>11}")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    for name, sol in sols.items():
        de = np.abs(energy(sol.u) - e0) / e_scale
        dk = np.abs(invariant_k(sol.u) - k0) / abs(k0)
        print(f"{name:<16}{sol.status:<10}{sol.t[-1]:>10.1f}{de.max():>19.2e}{dk.max():>13.2e}{sol.nfev:>11}")
        # Largest error up to that time, so that the oscillation of Trapezoidal does not cover the other curves.
        stride = max(1, len(sol.t) // 800)
        style = dict(STYLE[name], markevery=max(1, len(sol.t[::stride]) // 8))
        axes[0].semilogy(sol.t[1::stride], np.maximum.accumulate(de[1:])[::stride], label=name, **style)
        axes[1].semilogy(sol.t[1::stride], np.maximum.accumulate(dk[1:])[::stride], label=name, **style)
    axes[0].set_ylabel("Maximum |ΔE| / ($v_t^2/2$)")
    axes[1].set_ylabel("Maximum |ΔK / $K_0$|")
    axes[1].set_xlabel("Time (s)")
    axes[0].set_title("Euler loses conservation; other errors stay small over 100 periods")
    axes[1].legend(ncols=3, loc="lower right")
    fig.tight_layout()
    save(fig, "exp3_conservation.png")


if __name__ == "__main__":
    main()
