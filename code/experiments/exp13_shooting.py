"""Experiment 13: finding the loop boundary with the shooting method.

Miss function: for a glider that starts at theta0 = 0 with speed v0, g_n(v0) = w_x is the signed
horizontal speed when it reaches the apex for the nth time (w_y crossing + → −). If it loops, g < 0;
if not, g > 0; the root is the nth loop boundary. The root is simple, so the secant method converges
locally with order ≈ 1.618.

Starts that are compared (each g call is one forward integration, stopped at the nth apex):
  * bisection on the sign of g, interval v2 ± 2.5 m/s (v2: second-order formula of Experiment 11b)
  * secant from the two ends of the same interval
  * secant from the first-order formula (v1 and v1 + 0.05 m/s)
  * secant from the second-order formula (v2 and v2 + 0.05 m/s)
No method uses the known boundary. Stopping rules: bisection, half-width of the interval < 1e-10 m/s;
secant, last step < 1e-10 m/s and |g| < 1e-11. The reference (backward integration from the zero-speed
point, Experiment 11b) is computed afterwards and is used only to report the error.
Output: figures/exp13_shooting.png and figures/exp13_output.txt.
"""
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import exp11b_second_order as e11b
from exp11b_second_order import VT, a, b, boundaries_

ROOT_DIR = Path(__file__).resolve().parent.parent
LD = 34.0
EPS = 1.0 / LD
GOAL = 1e-10  # m/s, stopping rule on the step or the half-width
FTOL = 1e-11  # stopping rule on |g| (in units of z)
HALF_WIDTH = 2.5  # m/s, starting interval: second-order formula ± this value
RTOL, ATOL = 1e-13, 1e-15


def forward(t, w):
    x, y = w
    r = np.hypot(x, y)
    return [-r * (y + EPS * x), -1.0 + r * (x - EPS * y)]


COUNTER = {"nfev": 0}


def g(z0, n):
    """Signed horizontal speed at the nth apex (in units of z)."""
    if not np.isfinite(z0) or z0 <= 1.0:
        raise ValueError(f"The initial speed must satisfy z0 > 1.0 and be finite (given: {z0}).")

    def apex(t, w):
        return w[1]

    apex.direction = -1
    apex.terminal = int(n)
    sol = solve_ivp(forward, (0.0, 6.0 * n + 6.0), [z0, 0.0], method="DOP853", rtol=RTOL, atol=ATOL, events=apex)
    COUNTER["nfev"] += sol.nfev
    if not sol.success:
        raise RuntimeError(f"g({z0}, n={n}): integration failed (status={sol.status}, msg={sol.message}).")
    if sol.status != 1 or len(sol.y_events[0]) != n:
        raise RuntimeError(f"apex number {n} event not found (z0={z0}, found {len(sol.y_events[0])}).")
    val = float(sol.y_events[0][-1][0])
    if not np.isfinite(val):
        raise RuntimeError(f"g({z0}, n={n}) gave an event value that is not finite (val={val}).")
    return val


def bisection(n, lo, hi):
    """Midpoints (z). Both ends are evaluated first; stops when the half-width is below GOAL."""
    path_ = []
    glo, ghi = g(lo, n), g(hi, n)
    if np.sign(glo) == np.sign(ghi):
        raise RuntimeError(f"No sign change in [{lo * VT:.4f}, {hi * VT:.4f}] m/s (n={n}); widen the interval.")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gm = g(mid, n)
        if np.sign(gm) == np.sign(glo):
            lo, glo = mid, gm
        else:
            hi = mid
        path_.append(0.5 * (lo + hi))
        if 0.5 * (hi - lo) * VT < GOAL:
            return path_
    raise RuntimeError(f"Bisection did not converge (n={n}).")


def secant(n, x0, x1):
    """Iterates (z). Stops when the last step is below GOAL and |g| is below FTOL."""
    path_ = []
    f0, f1 = g(x0, n), g(x1, n)
    for _ in range(40):
        denom = f1 - f0
        if not (np.isfinite(f0) and np.isfinite(f1)) or abs(denom) < 1e-30:
            raise RuntimeError(
                f"The secant denominator is not valid or too close to zero (n={n}, f0={f0}, f1={f1}, denom={denom})."
            )
        x2 = x1 - f1 * (x1 - x0) / denom
        if not np.isfinite(x2) or x2 <= 1.0:
            raise RuntimeError(f"Secant produced a dimensionless speed that is not valid (n={n}, x2={x2}).")
        x0, f0, x1 = x1, f1, x2
        f1 = g(x1, n)
        path_.append(x1)
        if f1 == 0.0 or (abs(x1 - x0) * VT < GOAL and abs(f1) < FTOL):
            return path_
    raise RuntimeError(f"The secant method did not converge (n={n}).")


def main():
    rows_ = []

    def write_line(s=""):
        print(s, flush=True)
        rows_.append(s)

    write_line(f"Experiment 13: shooting method in the Barba model, L/D = {LD:.0f}")
    write_line(f"Starting interval v2 ± {HALF_WIDTH} m/s; stopping rules: bisection half-width < {GOAL:.0e} m/s; secant |Δv| < {GOAL:.0e} m/s and |g| < {FTOL:.0e}")
    result_, starts = {}, {}
    for n in (1, 2, 3):
        z1 = sqrt(3) + EPS * a(n)
        z2 = z1 + EPS ** 2 * b(n)
        lo, hi = z2 - HALF_WIDTH / VT, z2 + HALF_WIDTH / VT
        starts[n] = (z1, z2)
        result_[n] = {}
        for name_, fn in [("bisection", lambda: bisection(n, lo, hi)),
                       ("secant, from the interval ends", lambda: secant(n, lo, hi)),
                       ("secant, from the 1st-order formula", lambda: secant(n, z1, z1 + 0.05 / VT)),
                       ("secant, from the 2nd-order formula", lambda: secant(n, z2, z2 + 0.05 / VT))]:
            COUNTER["nfev"] = 0
            path_ = fn()
            result_[n][name_] = dict(path_=path_, calls=len(path_) + 2, nfev=COUNTER["nfev"])  # 2: the two starting values

    # The reference is computed only now; it does not take part in the searches above.
    reference = boundaries_(EPS, 3)
    ratios = []
    for n in (1, 2, 3):
        zd = reference[n - 1]
        z1, z2 = starts[n]
        write_line()
        write_line(f"n = {n}: reference boundary {VT * zd:.10f} m/s; 1st order {VT * z1:.4f}, 2nd order {VT * z2:.4f}")
        for name_, s in result_[n].items():
            s["error"] = [abs(z - zd) * VT for z in s["path_"]]
            write_line(f"  {name_:35s}: {s['calls']:3d} integrations, {s['nfev']:7d} f calls, |v - v_ref| = {s['error'][-1]:.1e} m/s")
        ratios.append(result_[n]["bisection"]["nfev"] / result_[n]["secant, from the 2nd-order formula"]["nfev"])
        boundaries_(EPS, n)
        write_line(f"  for comparison, one backward spiral run stopped at boundary {n}: {e11b.COUNTER['nfev']} f calls")
    write_line()
    write_line(f"Bisection needs {min(ratios):.1f}–{max(ratios):.1f} times as many f calls as the secant method from the 2nd-order formula.")

    colour = {"bisection": "#8a8f96", "secant, from the interval ends": "#2b2b2b",
            "secant, from the 1st-order formula": "#e08a1e", "secant, from the 2nd-order formula": "#b3151b"}
    fig, axis_ = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, constrained_layout=True)
    for s, n in zip(axis_, (1, 2, 3)):
        for name_, d in result_[n].items():
            x = np.arange(1, len(d["error"]) + 1) + 2
            s.semilogy(x, np.maximum(d["error"], 1e-13), "o-", ms=3.5, lw=1.5, color=colour[name_], label=name_)
        s.axhline(GOAL, color="0.35", lw=1, ls="--")
        s.set_title(f"boundary n = {n}", loc="left", fontsize=11)
        s.set_xlabel("number of integrations (g calls)")
        s.grid(alpha=0.25, which="both")
    axis_[0].set_ylabel("$|v - v_{ref}|$ (m/s)")
    axis_[0].text(11, GOAL * 2.5, "step target 10⁻¹⁰ m/s", fontsize=9, color="0.3")
    axis_[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    out = ROOT_DIR / "figures" / "exp13_shooting.png"
    fig.savefig(out, dpi=170)
    print("\nfigure:", out.relative_to(ROOT_DIR))
    (ROOT_DIR / "figures" / "exp13_output.txt").write_text("\n".join(rows_) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
