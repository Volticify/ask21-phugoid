"""Experiments 1 and 2: convergence, period and cost (no drag, small amplitude)."""

import numpy as np
import matplotlib.pyplot as plt

from common import (
    T_THEORY, V_T, initial_state, measured_period, reference, reference_period,
    rhs_no_drag, save, setup_style, STYLE,
)
from methods import FIXED_STEP_METHODS, rkf45

AMPLITUDE = 0.01
N_PERIODS = 5
DTS = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625]
TOLS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
PERIOD_LIMIT = 0.001  # accepted relative error of the period


def state_error(u, ref_u):
    return max(abs(u[0] - ref_u[0]) / V_T, abs(u[1] - ref_u[1]))


def fit_slope(xs, ys):
    return np.polyfit(np.log(xs), np.log(ys), 1)[0]


def main():
    setup_style()
    u0 = initial_state(AMPLITUDE)
    t_end = N_PERIODS * T_THEORY
    # The reference error must stay well below the smallest method error, so the tolerance is near its limit.
    ref = reference(rhs_no_drag, u0, t_end, tol=2.3e-14)
    ref_u = ref.y[:, -1]
    t_ref = reference_period(rhs_no_drag, u0)
    print(f"Experiment 1: A = {AMPLITUDE}, T theory = {T_THEORY:.4f} s, T reference = {t_ref:.4f} s")

    results = {}
    print(f"{'method':<16}{'order':>8}{'largest dt (s)':>17}")
    for name, method in FIXED_STEP_METHODS.items():
        rows = []
        for dt in DTS:
            sol = method(rhs_no_drag, (0.0, t_end), u0, dt)
            if sol.status != "ok":
                continue
            err = state_error(sol.u[-1], ref_u)
            long_run = method(rhs_no_drag, (0.0, 20 * T_THEORY), u0, dt)
            period = measured_period(long_run.t, long_run.u[:, 1])
            rows.append((dt, err, sol.nfev, abs(period - t_ref) / t_ref, t_end / (len(sol.t) - 1)))
        results[name] = rows
        # Asymptotic range: the three smallest real steps whose error is above the reference error
        fit = [(h, e) for _, e, _, _, h in rows if e > 1e-11][-3:]
        slope = fit_slope(*zip(*fit))
        ok = [d for d, _, _, pe, _ in rows if pe < PERIOD_LIMIT]
        print(f"{name:<16}{slope:>8.2f}{(max(ok) if ok else float('nan')):>17}")

    adaptive = []
    for tol in TOLS:
        sol = rkf45(rhs_no_drag, (0.0, t_end), u0, tol)
        adaptive.append((tol, state_error(sol.u[-1], ref_u), sol.nfev))
    print("RKF45 (tol, error, f calls):")
    for row in adaptive:
        print(f"  {row[0]:.0e}  {row[1]:.2e}  {row[2]}")

    print("\nExperiment 2: f calls needed to reach an error of 1e-6 (log-log interpolation)")
    costs = {n: [(c, e) for _, e, c, _, _ in r] for n, r in results.items()}
    costs["RKF45"] = [(c, e) for _, e, c in adaptive]
    for name, pts in costs.items():
        pts = sorted(pts)
        below = next((i for i, (_, e) in enumerate(pts) if e < 1e-6), None)
        if below is None or below == 0:
            print(f"  {name:<16}not in range")
            continue
        (c0, e0), (c1, e1) = pts[below - 1], pts[below]
        w = (np.log(1e-6) - np.log(e0)) / (np.log(e1) - np.log(e0))
        print(f"  {name:<16}{np.exp(np.log(c0) + w * (np.log(c1) - np.log(c0))):>10.0f}")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, rows in results.items():
        ax.loglog([r[4] for r in rows], [r[1] for r in rows], label=name, **STYLE[name])
    ax.set(xlabel="Step size Δt (s)", ylabel="Error at the final time, max(|Δv|/$v_t$, |Δθ|)")
    ax.set_title("Slopes follow the theoretical order")
    ax.legend(ncols=2, loc="upper left")
    save(fig, "exp1_convergence.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, pts in costs.items():
        pts = sorted(pts)
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], label=name, **STYLE[name])
    ax.set(xlabel="Total f calls", ylabel="Error at the final time, max(|Δv|/$v_t$, |Δθ|)")
    ax.set_title("For the same error, higher order is much cheaper")
    ax.legend(ncols=2, loc="upper right")
    save(fig, "exp2_cost.png")


if __name__ == "__main__":
    main()
