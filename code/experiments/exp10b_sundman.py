"""Experiment 10b: polar form with Sundman time (dt = v ds).

Same test as Experiment 10: first loop boundary v_b at θ0 = 0; δ* is the smallest δ for which both +δ and −δ
are counted correctly. When the polar equations are multiplied by v (ds = dt / v), the 1/v singularity goes away:

    dv/ds = v (−g sin θ − K v² / (L/D)),   dθ/ds = −g cos θ + K v²,   dt/ds = v,   K = g / v_t².

The right-hand side is a smooth (polynomial and trigonometric) function of v and θ, so each method is expected
to recover its theoretical order. Euler, Modified Euler and RK4 are used with constant Δs; the solution stops
when it reaches t = 12 s. The cost is the number of f calls needed to resolve δ = 10⁻⁴ m/s, as in Experiment 10.
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import INK_2, STYLE, plt, save, setup_style
from exp10_methods_at_boundary import DTS, EXPONENTS, T_END, TARGET, boundary_speed, fit
from exp10_methods_at_boundary import run as run_t
from exp10_methods_at_boundary import smallest_resolved as resolved_t
from methods import rk4
from model import ASK21

G = ASK21.g
K = G / ASK21.v_t**2
LD = ASK21.ld_ratio
DS = [0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002]  # s²/m
S_MAX = 60.0


def rhs(v, th):
    return v * (-G * math.sin(th) - K * v * v / LD), -G * math.cos(th) + K * v * v


def step_euler(v, th, t, h):
    a, b = rhs(v, th)
    return v + h * a, th + h * b, t + h * v


def step_heun(v, th, t, h):
    a1, b1 = rhs(v, th)
    v1, th1 = v + h * a1, th + h * b1
    a2, b2 = rhs(v1, th1)
    return v + h / 2 * (a1 + a2), th + h / 2 * (b1 + b2), t + h / 2 * (v + v1)


def step_rk4(v, th, t, h):
    a1, b1 = rhs(v, th)
    v2, th2 = v + h / 2 * a1, th + h / 2 * b1
    a2, b2 = rhs(v2, th2)
    v3, th3 = v + h / 2 * a2, th + h / 2 * b2
    a3, b3 = rhs(v3, th3)
    v4, th4 = v + h * a3, th + h * b3
    a4, b4 = rhs(v4, th4)
    return (v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), th + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4),
            t + h / 6 * (v + 2 * v2 + 2 * v3 + v4))


METHODS = {"Euler": (step_euler, 1, 1), "Modified Euler": (step_heun, 2, 2), "RK4": (step_rk4, 4, 4)}


def run(name, v0, ds):
    """(number of loops or None, f calls, s at t = 12 s)."""
    step, stages, _ = METHODS[name]
    v, th, t, n = v0, 0.0, 0.0, 0
    while t < T_END:
        v, th, t = step(v, th, t, ds)
        n += 1
        if not (v > 0.0 and math.isfinite(th)) or n * ds > S_MAX:
            return None, n * stages, n * ds
    count = math.floor((th + math.pi) / (2 * math.pi)) - math.floor(math.pi / (2 * math.pi))
    return count, n * stages, n * ds


def smallest_resolved(name, vb, ds):
    best, cost = math.nan, {}
    for k in EXPONENTS:
        d = 10.0**-k
        up, nf_up, _ = run(name, vb + d, ds)
        lo, nf_lo, _ = run(name, vb - d, ds)
        if up != 1 or lo != 0:
            break
        best = d
        cost[d] = max(nf_up, nf_lo)
    return best, cost


def row_t(args):
    """δ*(Δt) for RK4 with time steps as in Experiment 10 (Cartesian or polar)."""
    form, dt, vb = args
    return resolved_t(lambda v0: run_t(form, rk4, v0, dt), vb)


def compare(vb, sundman):
    """RK4 in three forms: δ* against f calls (accuracy and cost), and the figure."""
    floor = 10.0**-EXPONENTS[-1]
    jobs = [(form, dt, vb) for form in ("cart", "polar") for dt in DTS]
    with Pool(min(16, len(jobs))) as pool:
        out = pool.map(row_t, jobs)
    rows = {form: [d for (fm, _, _), d in zip(jobs, out) if fm == form] for form in ("cart", "polar")}
    pts = {}
    for form, label in (("cart", "Cartesian"), ("polar", "polar")):
        pts[label] = [(4 * round(T_END / dt), d) for dt, d in zip(DTS, rows[form]) if math.isfinite(d) and d > floor]
    row, costs = sundman
    pts["Sundman"] = [(c[d], d) for d, c in zip(row, costs) if math.isfinite(d) and d > floor]
    print("\nRK4, same test: (f calls, smallest δ resolved)")
    print(f"  Cartesian Δt: " + ", ".join(f"{dt:g}→{d:.1e}" for dt, d in zip(DTS, rows['cart'])))
    print(f"  Polar Δt:     " + ", ".join(f"{dt:g}→{d:.1e}" for dt, d in zip(DTS, rows['polar'])))
    fits = {}
    for label, pp in pts.items():
        x, y = np.log(np.array(pp, dtype=float)).T
        s, c = np.polyfit(x, y, 1)
        fits[label] = (s, c)
        print(f"  {label:<10} δ ∝ f^{s:.2f}   " + ", ".join(f"({int(a):,}, {b:.1e})" for a, b in pp))
    for target in (1e-4, 1e-6, 1e-8, 1e-10):
        cells = [f"{lab} ≈{math.exp((math.log(target) - c) / s):,.0f}" for lab, (s, c) in fits.items()]
        print(f"  δ = {target:.0e}: f (from the curve): " + ", ".join(cells))
    (sk, ck), (ss, cs) = fits["Cartesian"], fits["Sundman"]
    lnf = (cs - ck) / (sk - ss)
    print(f"  Where Sundman overtakes Cartesian (crossing of the curves): f ≈ {math.exp(lnf):.2e}, "
          f"δ ≈ {math.exp(sk * lnf + ck):.1e} m/s")

    setup_style()
    st = STYLE["RK4"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for label, ls, fill, dy in (("Cartesian", "-", st["color"], -14), ("Sundman", "--", st["color"], -9),
                                ("polar", ":", "none", 0)):
        x, y = np.array(pts[label], dtype=float).T
        ax.loglog(x, y, color=st["color"], linestyle=ls, marker=st["marker"], markersize=7,
                  markerfacecolor=fill, markeredgecolor=st["color"], linewidth=1.6)
        ax.annotate(label, (x[-1], y[-1]), xytext=(8 if label != "Cartesian" else -28, dy), textcoords="offset points",
                    color=INK_2, fontsize=10, va="center")
    ax.axhline(TARGET, color=INK_2, linewidth=0.8, linestyle=(0, (2, 3)))
    ax.text(150, TARGET * 1.6, "δ = 10⁻⁴ m/s", color=INK_2, fontsize=8)
    ax.set_xlabel("f calls (12 s solution)")
    ax.set_ylabel("Smallest δ resolved correctly (m/s)")
    ax.set_title("RK4: three forms in the same boundary test")
    ax.set_xlim(1e2, 2e6)
    ax.set_ylim(bottom=2e-10)
    save(fig, "exp10b_sundman.png")


def main():
    t0 = time.time()
    vb = boundary_speed()
    print("=" * 72)
    print(f"Experiment 10b: polar form with Sundman time, first boundary v_b = {vb:.9f} m/s")
    print(f"  {'method':<16}" + "".join(f"{ds:>9}" for ds in DS) + "   slope  (expected)")
    rows = {}
    for name, (_, _, p) in METHODS.items():
        row, costs = [], []
        for ds in DS:
            d, c = smallest_resolved(name, vb, ds)
            row.append(d)
            costs.append(c)
        rows[name] = (row, costs)
        print(f"  {name:<16}" + "".join(f"{v:9.1e}" for v in row) + f"   {fit(DS, row)[0]:4.2f}  ({p})", flush=True)
    print(f"\n  δ = {TARGET:.0e} m/s: f calls needed to resolve it (up to t = 12 s; ≈: extrapolated from the curve):")
    for name, (row, costs) in rows.items():
        ok = [(ds, c) for ds, v, c in zip(DS, row, costs) if math.isfinite(v) and v <= TARGET]
        if ok:
            ds, c = max(ok, key=lambda x: x[0])
            nf = c.get(TARGET) or min(val for key, val in c.items() if key <= TARGET)
            print(f"    {name:<16} Δs = {ds:g}: {nf:,} f")
        else:
            s, c0 = fit(DS, row)
            ds_need = math.exp((math.log(TARGET) - c0) / s)
            _, nf, s_end = run(name, vb + TARGET, ds_need)
            print(f"    {name:<16} ≈{nf:,} f (Δs ≈ {ds_need:.2e})")
    _, _, s12 = run("RK4", vb + TARGET, 1e-4)
    print(f"  s corresponding to t = 12 s (δ = 1e-4): {s12:.3f} s²/m")
    compare(vb, rows["RK4"])
    print(f"  time {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
