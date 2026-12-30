"""Experiment 7: do the methods give the correct regime near the separatrix K = 0?

In the drag-free model, trajectories with K > 0 make a phugoid oscillation (v_x is always
positive) and trajectories with K < 0 loop (v_x becomes negative at the apex). Starting at
theta = 0 with v0 = (1 + eps) sqrt(3) v_t gives K0 = -2 sqrt(3) v_t eps + O(eps^2), so
eps > 0 means a loop and eps < 0 means phugoid. The true regime is known analytically from
the sign of K0; no reference solution is needed.

The regime is decided by the sign of K at the moment when the speed of the numerical
solution is smallest: at that moment the solution lies on the true trajectory with this
value of K. Looking for an interval with v_x < 0 at the apex is not enough: for small eps the
loop lasts about v_min/g and falls between two steps.

A method goes to the wrong regime when its numerical error in K exceeds |K0|. So for each
method the smallest eps that it resolves correctly (eps*) is measured and compared with the
estimate eps* ~ |dK(apex)| / (2 sqrt(3) v_t). In the figure eps is written as δ_0.
"""

import math
from functools import partial

import numpy as np
from scipy.integrate import solve_ivp

from common import STYLE, V_T, Y0, plt, save, setup_style
from methods import FIXED_STEP_METHODS, implicit_midpoint, projected, rkf45
from model import f, f_cartesian, invariants_cartesian, invariants_polar

T_END = 8.0  # the apex is at about t = 5.79 s; whether it loops is decided here
EXPONENTS = np.arange(1.0, 13.01, 0.5)  # eps = 10^-k
DTS = [0.04, 0.02, 0.01, 0.005]
DT_POLAR = 0.01
TOLS = [1e-4, 1e-6, 1e-8, 1e-10]
DK_SCALE = 2.0 * math.sqrt(3.0) * V_T  # |dK0/deps|

rhs_polar = partial(f, drag=False)
rhs_cart = partial(f_cartesian, drag=False)

METHODS = dict(FIXED_STEP_METHODS)
METHODS["Midpoint"] = implicit_midpoint
METHODS["RK4 + projection"] = projected("RK4", invariants_cartesian)
EXTRA_STYLE = {
    "Midpoint": {"color": "#7a5c9e", "marker": "X"},
    "RK4 + projection": {"color": "#0b0b0b", "marker": "*"},
}


def style(name):
    return STYLE.get(name) or EXTRA_STYLE[name]


def start(eps):
    return np.array([(1.0 + eps) * math.sqrt(3.0) * V_T, 0.0, 0.0, Y0])


def regime(sol, cartesian):
    """'phugoid', 'loop', or 'stopped' if the method stopped before the apex."""
    if sol.status != "ok":
        return "stopped"
    if cartesian:
        speed = np.hypot(sol.u[:, 0], sol.u[:, 1])
        i = int(np.argmin(speed))
        k = invariants_cartesian(sol.u[i])[0][1]
    else:
        i = int(np.argmin(sol.u[:, 0]))
        k = invariants_polar(sol.u[i])[0][1]
    return "loop" if k < 0.0 else "phugoid"


def min_speed(eps):
    """Minimum speed on the true trajectory (DOP853 with tight tolerances, Cartesian)."""
    sol = solve_ivp(rhs_cart, (0.0, T_END), start(eps), method="DOP853", rtol=1e-13, atol=1e-13,
                    dense_output=True)
    grid = np.linspace(4.0, 7.0, 300001)
    return np.min(np.hypot(*sol.sol(grid)[:2]))


def truth(eps):
    return "loop" if eps > 0 else "phugoid"


def smallest_resolved(run):
    """Smallest eps reached, from large to small, while both +eps and -eps are correct.

    run(eps) returns the regime. nan if none is correct, the smallest eps if all are correct.
    """
    best = math.nan
    for k in EXPONENTS:
        eps = 10.0**-k
        if run(eps) != truth(eps) or run(-eps) != truth(-eps):
            break
        best = eps
    return best


def k_drift(method, rhs, dt):
    """|K - K0| at the step of minimum speed on the eps = 0 (exactly singular) trajectory."""
    sol = method(rhs, (0.0, T_END), start(0.0), dt)
    i = int(np.argmin(np.hypot(sol.u[:, 0], sol.u[:, 1])))
    return abs(invariants_cartesian(sol.u[i])[0][1] - invariants_cartesian(sol.u[0])[0][1])


def main():
    setup_style()
    print("Experiment 7: regime near the separatrix K = 0 (no drag, t = 0..8 s)")
    print("eps* = smallest eps for which the regimes of both +eps and -eps are found correctly")
    print(f"estimate = |dK| / (2 sqrt(3) v_t), error in K at the apex of the eps = 0 trajectory\n")

    print("Minimum speed on the true trajectory (size of the loop):")
    for k in (2, 4, 6):
        print(f"  eps = +1e-{k}: v_min = {min_speed(10.0**-k):.2e} m/s")
    print()
    print(f"Polar form, dt = {DT_POLAR} s:")
    for name, method in METHODS.items():
        if name == "RK4 + projection":
            continue
        eps_star = smallest_resolved(lambda e: regime(method(rhs_polar, (0.0, T_END), start(e), DT_POLAR), False))
        stops = next((10.0**-k for k in EXPONENTS
                      if regime(method(rhs_polar, (0.0, T_END), start(-10.0**-k), DT_POLAR), False) == "stopped"),
                     math.nan)
        print(f"  {name:<18} eps* = {eps_star:8.1e}   first stops at eps = {stops:8.1e}")

    print("\nCartesian form:")
    print(f"  {'method':<18}" + "".join(f"{'dt=' + str(dt):>22}" for dt in DTS))
    table = {}
    for name, method in METHODS.items():
        row = []
        for dt in DTS:
            eps_star = smallest_resolved(lambda e: regime(method(rhs_cart, (0.0, T_END), start(e), dt), True))
            predicted = k_drift(method, rhs_cart, dt) / DK_SCALE
            row.append((eps_star, predicted))
        table[name] = row
        print(f"  {name:<18}" + "".join(f"{e:>10.1e} ({p:8.1e})" for e, p in row))
    print("  in brackets: estimate")

    print("\nRKF45:")
    for tol in TOLS:
        polar = smallest_resolved(lambda e: regime(rkf45(rhs_polar, (0.0, T_END), start(e), tol, h0=0.01), False))
        cart = smallest_resolved(lambda e: regime(rkf45(rhs_cart, (0.0, T_END), start(e), tol, h0=0.01), True))
        print(f"  tol = {tol:.0e}: polar eps* = {polar:8.1e}, Cartesian eps* = {cart:8.1e}")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    floor = 10.0**-EXPONENTS[-1]
    for name, row in table.items():
        values = [e if not math.isnan(e) else math.nan for e, _ in row]
        ax.loglog(DTS, values, label=name, **style(name))
        if name != "RK4 + projection":  # its estimate is at round-off level, not meaningful
            ax.loglog(DTS, [p for _, p in row], color=style(name)["color"], linestyle=":", linewidth=1)
    ax.axhline(floor, color="#a8a7a3", linewidth=1)
    ax.text(0.0062, floor * 0.25, "smallest $\\delta_0$ scanned = $10^{-13}$", color="#52514e", fontsize=8, ha="left")
    ax.set_ylim(1e-14, 0.3)
    ax.set(xlabel="Step size Δt (s)", ylabel="Smallest $\\delta_0$ resolved correctly")
    ax.set_title("RK4 with projection finds the correct regime for every $\\delta_0$ scanned")
    ax.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=9)
    fig.tight_layout()
    save(fig, "exp7_separatrix.png")


if __name__ == "__main__":
    main()
