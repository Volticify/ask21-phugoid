"""Experiment 4: effect of amplitude on the period, damping by drag and steady glide."""

import math

import numpy as np
import matplotlib.pyplot as plt

from common import (
    G, T_THEORY, V_T, initial_state, measured_period, reference_period, rhs_drag,
    rhs_no_drag, save, setup_style, STYLE, Y0,
)
from methods import rk4
from model import ASK21

AMPLITUDES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.72]
DT = 0.01
LD = ASK21.ld_ratio


def glide_equilibrium():
    theta = -math.atan(1.0 / LD)
    return np.array([V_T * math.sqrt(math.cos(theta)), theta])


def linear_mode():
    """Eigenvalue of the (v, theta) subsystem at equilibrium (finite difference)."""
    eq = glide_equilibrium()
    jac = np.empty((2, 2))
    for j in range(2):
        d = np.zeros(4)
        d[j] = 1e-6
        base = np.array([eq[0], eq[1], 0.0, Y0])
        jac[:, j] = ((rhs_drag(0.0, base + d) - rhs_drag(0.0, base - d)) / 2e-6)[:2]
    lam = np.linalg.eigvals(jac)
    return lam[np.argmax(lam.imag)]


def amplitude_study(fig_ax):
    print(f"Experiment 4a: amplitude and period (RK4, dt = {DT} s)")
    print(f"{'v_max/v_t':>10}{'T ref (s)':>11}{'T/T_theory':>11}{'T RK4 (s)':>11}{'v_min (m/s)':>13}")
    ratios, periods = [], []
    for a in AMPLITUDES:
        u0 = initial_state(a)
        t_ref = reference_period(rhs_no_drag, u0)
        sol = rk4(rhs_no_drag, (0.0, 12 * t_ref), u0, DT)
        t_num = measured_period(sol.t, sol.u[:, 1])
        print(f"{1 + a:>10.2f}{t_ref:>11.4f}{t_ref / T_THEORY:>11.4f}{t_num:>11.4f}{sol.u[:, 0].min():>13.2f}")
        ratios.append(1 + a)
        periods.append(t_ref / T_THEORY)
    fig_ax.axhline(1.0, color="#52514e", linewidth=1, linestyle="--")
    fig_ax.plot(ratios, periods, **STYLE["RK4"])
    fig_ax.set(xlabel="Initial speed $v_0/v_t$  (θ₀ = 0)", ylabel="$T / T_{theory}$")
    fig_ax.set_title("Amplitude hardly affects the period: at most 2.2% longer")
    return dict(zip(ratios, periods))


def drag_study():
    u0 = initial_state(0.2)
    t_end = 400.0  # about seven times the time constant
    sol = rk4(rhs_drag, (0.0, t_end), u0, DT)
    free = rk4(rhs_no_drag, (0.0, t_end), u0, DT)
    eq = glide_equilibrium()
    lam = linear_mode()
    sigma, omega = -lam.real, lam.imag

    # The peaks show that the deviation decays exponentially; it is measured about equilibrium.
    dev = sol.u[:, 0] - eq[0]
    peaks = np.where((dev[1:-1] > dev[:-2]) & (dev[1:-1] > dev[2:]) & (dev[1:-1] > 1e-6))[0] + 1
    fitted = -np.polyfit(sol.t[peaks], np.log(dev[peaks]), 1)[0]

    print(f"\nExperiment 4b: drag, L/D = {LD:.0f}, A = 0.2")
    print(f"  equilibrium: v = {eq[0]:.4f} m/s, theta = {math.degrees(eq[1]):.3f} degrees")
    print(f"  t = {t_end} s state: v = {sol.u[-1, 0]:.4f} m/s, theta = {math.degrees(sol.u[-1, 1]):.3f} degrees")
    print(f"  glide ratio over the last 50 s: {(sol.u[-1, 2] - sol.u[-5001, 2]) / (sol.u[-5001, 3] - sol.u[-1, 3]):.2f}")
    print(f"  linear mode: sigma = {sigma:.5f} 1/s, T_d = {2 * math.pi / omega:.3f} s, time constant = {1 / sigma:.2f} s")
    print(f"  from the simulation ({len(peaks)} peaks): sigma = {fitted:.5f} 1/s, time constant = {1 / fitted:.2f} s, "
          f"mean peak spacing = {np.diff(sol.t[peaks]).mean():.3f} s")
    # Trace of the Jacobian = -3 g/(v_t L/D): 2/3 comes from the speed, 1/3 from the glide angle.
    print(f"  closed approximation sigma = (3/2) g/(v_t L/D) = {1.5 * G / (V_T * LD):.4f} 1/s")
    print(f"  loss of y: {Y0 - sol.u[-1, 3]:.1f} m, x = {sol.u[-1, 2]:.1f} m")
    return sol, free, eq, sigma


def main():
    setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    amplitude_study(ax)
    save(fig, "exp4a_amplitude.png")

    sol, free, eq, sigma = drag_study()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.4))
    axes[0].plot(free.u[:, 2] / 1000, free.u[:, 3], color="#52514e", label="Drag-free")
    axes[0].plot(sol.u[:, 2] / 1000, sol.u[:, 3], color=STYLE["RK4"]["color"], label="L/D = 34")
    axes[0].set(xlabel="Horizontal distance x (km)", ylabel="Height y (m)")
    axes[0].set_title("Drag damps the oscillation; the glider settles into a steady glide")
    axes[0].legend(loc="lower left")
    axes[1].plot(sol.t, sol.u[:, 0], color=STYLE["RK4"]["color"], label="v(t)")
    env = (sol.u[0, 0] - eq[0]) * np.exp(-sigma * sol.t)
    axes[1].plot(sol.t, eq[0] + env, color="#52514e", linewidth=1, linestyle="--", label="Equilibrium speed ± deviation · e^(−σt)")
    axes[1].plot(sol.t, eq[0] - env, color="#52514e", linewidth=1, linestyle="--")
    axes[1].set(xlabel="Time (s)", ylabel="Speed v (m/s)", xlim=(0, 200))
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    save(fig, "exp4b_drag.png")


if __name__ == "__main__":
    main()
