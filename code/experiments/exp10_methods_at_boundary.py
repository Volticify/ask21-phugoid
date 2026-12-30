"""Experiment 10: fixed-step methods near the loop boundary.

For a horizontal start (θ0 = 0) the first loop boundary is v_b = 44.988 m/s
(Experiment 9). The true trajectory that starts with v0 = v_b + δ climbs almost
vertically at t ≈ 5.66 s, its speed falls to v_min ≈ 1.82 |δ|, and then for δ > 0
it tips backwards and loops (n = 1), for δ < 0 it falls forwards (n = 0). At the
moment of minimum speed v_y = 0 and v_x = ∓v_min; a loop is decided by whether
the path in the velocity plane passes to the left or to the right of zero.

Measured quantity δ*(Δt): the smallest δ for which both +δ and -δ are counted
correctly with the given step (δ is scanned from large to small and the scan
stops at the first error).

Estimate:
  Cartesian form (v_x, v_y): w = 0 is a Lipschitz point, the trajectory is unique
    and well defined. The count goes wrong when the error of the method exceeds
    v_min. But because of the factor |w| in f = (0, -g) + |w| M w, f is only
    C^{1,1} at w = 0: its second derivative jumps there. A step that passes near
    zero contains this kink and makes a local error of O(Δt³). Expected:
    δ* ∝ Δt^min(p, 3) (Euler 1, Heun 2, RK4 3 and not 4).
    Quantitative estimate: the |v_x| at which the numerical path started exactly
    on the boundary (δ = 0) crosses the axis v_y = 0, divided by 1.824. The error
    depends on where in the step the kink falls (the phase), so the start is
    shifted along the same trajectory by 10 different phases and the worst case
    is taken.
  Polar form (v, θ): dθ/dt ≈ -(g/v) cos θ becomes very large near v_min.
    At the apex dv/dt ≈ -g, so if v_min is below g Δt, the drop in one step, the
    method jumps to v ≤ 0 and stops. This is the same for every order:
    δ* ∝ Δt. The advantage of high order is lost at this point.

Counting detail: in the Cartesian solution the axis is crossed between two steps.
The count uses cubic Hermite interpolation with the values of f at the ends of
the step. The error of linear interpolation is also of size K g² Δt³ / 24 here;
it is reported for comparison.
"""

import math
import sys
import time
from functools import partial

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

from common import INK_2, STYLE, plt, save, setup_style
from exp9_loop_map import loops_dop853, ray_crossings, spiral
from methods import euler, modified_euler, rk4, rkf45
from model import ASK21, f, f_cartesian

G = ASK21.g
K = G / ASK21.v_t**2
T_END = 12.0
DTS = [0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]
EXPONENTS = np.arange(0.0, 9.01, 0.25)  # δ = 10^-k m/s
TOLS = [1e-4, 1e-6, 1e-8, 1e-10]
METHODS = {"Euler": euler, "Modified Euler": modified_euler, "RK4": rk4}
ORDER = {"Euler": 1, "Modified Euler": 2, "RK4": 4}
STAGES = {"Euler": 1, "Modified Euler": 2, "RK4": 4}
TARGET = 1e-4  # δ for the cost comparison (m/s)
DTS_PHASE = DTS[:7]  # below 0.001 s round-off error dominates
PHASES = np.arange(10) / 10.0
SLOPE_V = 1.824  # v_min / δ (measured below)

rhs_cart = partial(f_cartesian, drag=True)
rhs_polar = partial(f, drag=True)


def boundary_speed():
    """First boundary on the ray θ0 = 0: the speed at which the spiral first crosses the ray."""
    return ray_crossings(spiral(60.0), 0.0)[0]


def axis_crossings(sol, hermite):
    """v_x at the crossing for each step where v_y goes from positive to negative."""
    w, t = sol.u[:, :2], sol.t
    idx = np.flatnonzero((w[:-1, 1] > 0.0) & (w[1:, 1] <= 0.0))
    out = []
    for i in idx:
        a, b = w[i], w[i + 1]
        if not hermite:
            s = a[1] / (a[1] - b[1])
            out.append(a[0] + s * (b[0] - a[0]))
            continue
        h = t[i + 1] - t[i]
        fa = np.asarray(rhs_cart(t[i], sol.u[i]))[:2]
        fb = np.asarray(rhs_cart(t[i + 1], sol.u[i + 1]))[:2]

        def p(s):
            h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
            h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
            return h00 * a + h10 * h * fa + h01 * b + h11 * h * fb

        s = 1.0 if b[1] == 0.0 else brentq(lambda s: p(s)[1], 0.0, 1.0, xtol=1e-15)
        out.append(p(s)[0])
    return out


def count_cart(sol, hermite=True):
    return int(sum(x < 0.0 for x in axis_crossings(sol, hermite)))


def count_polar(sol):
    """Net number of times θ passes π + 2πk in the polar solution; None if it stopped."""
    if sol.status != "ok":
        return None
    th0, th1 = sol.u[0, 1], sol.u[-1, 1]
    return math.floor((th1 + math.pi) / (2 * math.pi)) - math.floor((th0 + math.pi) / (2 * math.pi))


def run(form, method, v0, dt):
    u0 = np.array([v0, 0.0, 0.0, 1000.0])
    if form == "polar":
        return count_polar(method(rhs_polar, (0.0, T_END), u0, dt))
    return count_cart(method(rhs_cart, (0.0, T_END), u0, dt), hermite=(form == "cart"))


def smallest_resolved(classify, vb):
    """Smallest δ reached while both +δ and -δ are correct; nan if none is correct."""
    best = math.nan
    for k in EXPONENTS:
        d = 10.0**-k
        if classify(vb + d) != 1 or classify(vb - d) != 0:
            break
        best = d
    return best


def predicted(method, vb, dt):
    """|v_x| / 1.82 where the Cartesian numerical path started on the boundary crosses the axis."""
    sol = method(rhs_cart, (0.0, T_END), np.array([vb, 0.0, 0.0, 1000.0]), dt)
    return min(abs(x) for x in axis_crossings(sol, True)) / SLOPE_V


def phase_worst(method, exact, dt, hermite=True):
    """Worst case and median of the estimate when the start is shifted by φ Δt along the boundary trajectory."""
    vals = []
    for ph in PHASES:
        ts = ph * dt
        w0 = exact.sol(ts)
        sol = method(rhs_cart, (ts, ts + 8.0), np.array([w0[0], w0[1], 0.0, 1000.0]), dt)
        vals.append(min(abs(x) for x in axis_crossings(sol, hermite)) / SLOPE_V)
    return max(vals), float(np.median(vals))


def fit(dts, values):
    """log δ* = s log Δt + c; points at the floor and nan points are left out."""
    ok = [(math.log(t), math.log(v)) for t, v in zip(dts, values) if np.isfinite(v) and v > 10.0**-EXPONENTS[-1]]
    if len(ok) < 2:
        return math.nan, math.nan
    x, y = np.array(ok).T
    s, c = np.polyfit(x, y, 1)
    return float(s), float(c)


def true_min_speed(vb, d):
    sol = solve_ivp(lambda t, w: f_cartesian(t, np.r_[w, 0.0, 0.0])[:2], (0.0, 7.0), [vb + d, 0.0],
                    method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True)
    tt = np.linspace(5.0, 6.5, 30001)
    i = int(np.argmin(np.hypot(*sol.sol(tt))))
    res = minimize_scalar(lambda t: float(np.hypot(*sol.sol(t))), bounds=(tt[i - 2], tt[i + 2]),
                          method="bounded", options={"xatol": 1e-14})
    return res.fun, res.x


def main():
    setup_style()
    print("Experiment 10: fixed-step methods near the loop boundary (θ0 = 0, first boundary)")
    t0 = time.time()
    vb = boundary_speed()
    print(f"\nBoundary v_b = {vb:.9f} m/s (from the spiral)")
    print("  Check (DOP853, rtol 1e-11): "
          f"v_b + 1e-7 → {loops_dop853((vb + 1e-7, 0.0))} loop(s), v_b - 1e-7 → {loops_dop853((vb - 1e-7, 0.0))} loop(s)")
    print("  Minimum speed on the true trajectory:")
    for d in (1e-2, 1e-4, 1e-6):
        vmin, tmin = true_min_speed(vb, d)
        print(f"    δ = {d:.0e}: v_min = {vmin:.4e} m/s, v_min/δ = {vmin / d:.4f}, t = {tmin:.4f} s")

    forms = (("cart", "Cartesian (v_x, v_y), θ0 = 0, single phase"),
             ("polar", "Polar (v, θ), θ0 = 0"))
    results = {}
    for form, label in forms:
        print(f"\n{label}: δ*(Δt), m/s")
        print(f"  {'method':<16}" + "".join(f"{dt:>9}" for dt in DTS) + "   slope  (expected)")
        for name, method in METHODS.items():
            row = [smallest_resolved(lambda v0: run(form, method, v0, dt), vb) for dt in DTS]
            results[(form, name)] = row
            expected = {"cart": min(ORDER[name], 3), "polar": 1}[form]
            print(f"  {name:<16}" + "".join(f"{v:9.1e}" for v in row)
                  + f"   {fit(DTS, row)[0]:4.2f}  ({expected})", flush=True)

    exact = solve_ivp(lambda t, w: f_cartesian(t, np.r_[w, 0.0, 0.0])[:2], (0.0, 1.0), [vb, 0.0],
                      method="DOP853", rtol=1e-13, atol=1e-13, dense_output=True)
    print(f"\nCartesian, worst of 10 phases: |v_x(crossing)| / {SLOPE_V} (estimate of δ*), m/s")
    print(f"  {'method':<24}" + "".join(f"{dt:>9}" for dt in DTS_PHASE) + "   slope  median slope  (expected)")
    worst = {}
    for name, method, hermite in [(n, m, True) for n, m in METHODS.items()] + [("RK4", rk4, False)]:
        pairs = [phase_worst(method, exact, dt, hermite) for dt in DTS_PHASE]
        row, med = [p[0] for p in pairs], [p[1] for p in pairs]
        label = name + ("" if hermite else ", linear interpolation")
        worst[label] = row
        print(f"  {label:<24}" + "".join(f"{v:9.1e}" for v in row)
              + f"   {fit(DTS_PHASE, row)[0]:4.2f}  {fit(DTS_PHASE, med)[0]:12.2f}  ({min(ORDER[name], 3)})", flush=True)
    print("  single-phase estimate against directly measured δ* (θ0 = 0):")
    for name, method in METHODS.items():
        one = [predicted(method, vb, dt) for dt in DTS_PHASE]
        direct = results[("cart", name)][:len(DTS_PHASE)]
        ratio = [d / p for d, p in zip(direct, one) if np.isfinite(d) and d > 10.0**-EXPONENTS[-1]]
        print(f"    {name:<16} measured/estimate ratio: " + ", ".join(f"{r:.2f}" for r in ratio))

    print(f"\nδ = {TARGET:.0e} m/s: f calls needed to resolve it (12 s solution; ≈: extrapolated from the curve):")
    for form, label in (("cart", "Cartesian"), ("polar", "Polar")):
        parts = []
        for name in METHODS:
            row = results[(form, name)]
            ok = [dt for dt, v in zip(DTS, row) if np.isfinite(v) and v <= TARGET]
            if ok:
                parts.append(f"{name} {STAGES[name] * round(T_END / max(ok)):,}")
            else:
                s, c = fit(DTS, row)
                dt_need = math.exp((math.log(TARGET) - c) / s)
                parts.append(f"{name} ≈{STAGES[name] * T_END / dt_need:,.0f}")
        print(f"  {label:<10}: " + ", ".join(parts))

    print("\nAdaptive RKF45 (for comparison):")
    for tol in TOLS:
        cells = []
        for label, rhs, counter in (("Cartesian", rhs_cart, count_cart), ("Polar", rhs_polar, count_polar)):
            nfev = []

            def classify(v0):
                sol = rkf45(rhs, (0.0, T_END), np.array([v0, 0.0, 0.0, 1000.0]), tol, h0=0.01)
                nfev.append(sol.nfev)
                return counter(sol) if sol.status == "ok" else None

            d = smallest_resolved(classify, vb)
            cells.append(f"{label} δ* = {d:8.1e} ({int(np.median(nfev)):,} f)")
        print(f"  tol = {tol:.0e}: " + ";  ".join(cells))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    floor = 10.0**-EXPONENTS[-1]
    ax, bx = axes
    for name in METHODS:
        st = STYLE[name]
        ax.loglog(DTS_PHASE, worst[name], color=st["color"], marker=st["marker"])
        ax.text(DTS_PHASE[-1] * 0.85, worst[name][-1], f"{name}\nslope {fit(DTS_PHASE, worst[name])[0]:.1f}",
                color=INK_2, fontsize=8, ha="right", va="center")
        direct = np.array(results[("cart", name)][:len(DTS_PHASE)])
        keep = np.isfinite(direct) & (direct > floor)
        ax.loglog(np.array(DTS_PHASE)[keep], direct[keep], linestyle="none", marker=st["marker"],
                  markerfacecolor="none", markeredgecolor=st["color"], markersize=9, markeredgewidth=1.0)
        bx.loglog(DTS, results[("polar", name)], label=f"{name} (p = {ORDER[name]})", **st)
    bx.loglog(DTS, [G * dt / SLOPE_V for dt in DTS], color=INK_2, linestyle="--", linewidth=1.0,
              label="reference: $v_{min}$ = g Δt")
    ax.set_title("Cartesian: slope min(p, 3)")
    bx.set_title("Polar: slope 1 for every method")
    for a in axes:
        a.set_xlabel("Step size Δt (s)")
    ax.set_ylabel("Smallest δ resolved correctly (m/s)")
    ax.text(0.97, 0.04, "line: worst of 10 phases (estimate)\nopen marker: direct measurement at $\\theta_0$ = 0",
            transform=ax.transAxes, color=INK_2, fontsize=8, va="bottom", ha="right")
    bx.legend(loc="lower right", fontsize=9)
    ax.set_ylim(1e-11, 10.0)
    for a in axes:
        a.set_xlim(3.5e-4, 0.3)
    save(fig, "exp10_methods_at_boundary.png")
    print(f"\ntime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
