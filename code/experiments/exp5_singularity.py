"""Experiment 5: singularity near K = 0.

The trajectory that starts at theta = 0 with v0 = sqrt(3) v_t has K = 0, and v
reaches zero. The reference solution is computed in the non-singular (v_x, v_y)
form, so the errors of the methods in the (v, theta) form are measured independently.
"""

import math
from functools import partial

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from common import G, V_T, Y0, rhs_no_drag, save, setup_style
from methods import FIXED_STEP_METHODS, rkf45
from model import f_cartesian

RATIOS = [0.99, 1.0, 1.01]  # v0 / (sqrt(3) v_t)
T_END = 14.0
DT = 0.01
TOL = 1e-8
LABELS = {0.99: "K > 0 (phugoid)", 1.0: "K = 0 (singular)", 1.01: "K < 0 (loop)"}


def cartesian_reference(v0):
    rhs = partial(f_cartesian, drag=False)
    return solve_ivp(rhs, (0.0, T_END), [v0, 0.0, 0.0, Y0], method="DOP853",
                     rtol=1e-12, atol=1e-12, dense_output=True)


def velocity_error(sol, ref):
    """Error of the velocity vector when the method stops, in units of v_t."""
    t, u = sol.t[-1], sol.u[-1]
    w = ref.sol(t)
    return math.hypot(u[0] * math.cos(u[1]) - w[0], u[0] * math.sin(u[1]) - w[1]) / V_T


def min_speed_time(ref):
    """Minimum speed: coarse grid, then bounded refinement."""
    grid = np.linspace(0.0, T_END, 20001)
    i = int(np.argmin(np.hypot(*ref.sol(grid)[:2])))
    res = minimize_scalar(lambda t: math.hypot(*ref.sol(t)[:2]),
                          bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                          options={"xatol": 1e-12})
    return res.x, res.fun


def jacobian_eigenvalues(v, theta):
    """Eigenvalues of the (v, theta) subsystem (no drag)."""
    jac = np.array([
        [0.0, -G * math.cos(theta)],
        [G / v**2 * math.cos(theta) + G / V_T**2, G / v * math.sin(theta)],
    ])
    return np.linalg.eigvals(jac)


def main():
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    # The series in this plot are cases, not methods; the method colours are not used.
    colors = {0.99: "#e08a1e", 1.0: "#b3151b", 1.01: "#52514e"}
    for ratio in RATIOS:
        v0 = ratio * math.sqrt(3.0) * V_T
        ref = cartesian_reference(v0)
        t_star, v_star = min_speed_time(ref)
        u0 = np.array([v0, 0.0, 0.0, Y0])
        print(f"\nv0 = {ratio} sqrt(3) v_t = {v0:.3f} m/s, {LABELS[ratio]}")
        print(f"  reference: v_min = {v_star:.3e} m/s, t = {t_star:.4f} s; "
              f"time scale v/g = {v_star / G:.3g} s")
        for t_probe in (t_star - 0.05, t_star):
            w = ref.sol(t_probe)
            lam = jacobian_eigenvalues(math.hypot(w[0], w[1]), math.atan2(w[1], w[0]))
            print(f"  t = {t_probe:.4f} s, v = {math.hypot(w[0], w[1]):.3e} m/s: eigenvalues {lam[0]:.3g}, {lam[1]:.3g}")
        print(f"  {'method':<16}{'status':<10}{'end (s)':>10}{'vel. error/v_t':>16}{'f calls':>11}{'smallest h':>12}")
        sols = {n: m(rhs_no_drag, (0.0, T_END), u0, DT) for n, m in FIXED_STEP_METHODS.items()}
        sols["RKF45"] = rkf45(rhs_no_drag, (0.0, T_END), u0, TOL, h0=0.01)
        for name, sol in sols.items():
            h = np.diff(sol.t).min() if len(sol.t) > 1 else math.nan
            print(f"  {name:<16}{sol.status:<10}{sol.t[-1]:>10.4f}{velocity_error(sol, ref):>16.2e}{sol.nfev:>11}{h:>12.2e}")

        grid = np.linspace(0.0, T_END, 4000)
        axes[0].plot(grid, np.hypot(*ref.sol(grid)[:2]), color=colors[ratio], label=LABELS[ratio])
        adaptive = sols["RKF45"]
        axes[1].semilogy(adaptive.t[1:], np.diff(adaptive.t), color=colors[ratio], label=LABELS[ratio])

    axes[0].set(ylabel="Speed v (m/s)")
    axes[0].set_title("The RKF45 step collapses only when the speed really reaches zero")
    axes[0].legend(loc="lower left")
    axes[1].set(xlabel="Time (s)", ylabel="RKF45 step size h (s)")
    fig.tight_layout()
    save(fig, "exp5_singularity.png")


if __name__ == "__main__":
    main()
