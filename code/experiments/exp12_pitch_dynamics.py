"""Experiment 12: what happens to the loop map when pitch dynamics is added?

Model: model_pitch.py. The Barba model assumes that the nose turns to the
direction of the velocity instantly (Ω → ∞). When the speed goes to zero this
means turning infinitely fast, and the loop boundaries pass exactly through this
point. Here the pitch stiffness Ω is finite.

Questions:
1. As Ω grows, do the loop boundaries approach those of Barba (44.988, 49.063,
   54.188 …), and how fast?
2. How far do the boundaries move for realistic stiffness?
3. What does the glider do near the boundary (in Barba the speed fell to zero)?
4. Does a new kind of motion appear?

Start: θ0 = 0, in equilibrium (α = α0), with the turning rate of Barba (q0 = γ̇0).
Count: net rotation of the nose / 2π at τ = 150 (about 380 s), if the glider has settled by
then (rule: model_pitch.outcome). If it makes at least one more turn in the last 50 τ, the
motion is "sustained looping"; all other starts are "not settled".

Run: python exp12_pitch_dynamics.py              (computation + figure)
     python exp12_pitch_dynamics.py --plot-only  (figure only, from saved data)
"""

import math
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import FIGURES, GRID, INK, INK_2, SURFACE, V_T, plt, save, setup_style
from model_pitch import UNDECIDED, SUSTAINED, Aero, loop_index, outcome, simulate

ZETA = 0.5
AERO = Aero()
BARBA = [44.9883441, 49.0632498, 54.1883635, 60.74, 69.08]  # Experiments 9 and 11
V_GRID = np.round(np.arange(35.0, 75.001, 0.25), 2)
OMEGAS = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300]
OMEGAS_FIRST = [15, 20, 30, 50, 70, 100, 200, 500, 1000, 2000]
SENS_OMEGA = 50.0
DATA = FIGURES / "exp12_data.npz"
TAU_TOP = 8.0


def _cell(args):
    v0, om = args
    return outcome(v0, om, ZETA, AERO, V_T)


def first_boundary(om, zeta=ZETA, aero=AERO, lo=40.0, hi=64.0, iters=32):
    """v0 at which the number of loops goes from 0 to 1 (bisection)."""
    if outcome(lo, om, zeta, aero, V_T, 100.0, speed_band=None) != 0 or outcome(hi, om, zeta, aero, V_T, 100.0, speed_band=None) < 1:
        return math.nan
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if outcome(mid, om, zeta, aero, V_T, 100.0, speed_band=None) == 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _first(om):
    return first_boundary(om)


def _sens(args):
    label, zeta, kwargs = args
    return label, first_boundary(SENS_OMEGA, zeta, Aero(**kwargs))


def near_boundary(om, vb, dv=1e-6):
    """Behaviour at the apex of the paths on both sides of the boundary."""
    rows = []
    for sign in (-1.0, 1.0):
        sol = simulate(vb + sign * dv, om, ZETA, AERO, V_T, TAU_TOP, rtol=1e-11)
        tau = np.linspace(0.0, TAU_TOP, 80001)
        wx, wy, th, q = sol.sol(tau)
        z = np.hypot(wx, wy)
        i = int(np.argmin(z))
        alpha = th - np.arctan2(wy, wx)
        da = (alpha - AERO.alpha0 + np.pi) % (2 * np.pi) - np.pi
        rows.append({"sign": sign, "z_min": z[i], "tau_min": tau[i], "alpha_at_min": math.degrees(da[i]),
                     "max_abs_dalpha": math.degrees(np.max(np.abs(da[: i + 1]))),
                     "theta_at_min": math.degrees(th[i]), "q_at_min": q[i]})
    return rows


def compute():
    t0 = time.time()
    print("=" * 72)
    print("Experiment 12: pitch dynamics")
    a = AERO
    print(f"  force model (assumption): a = {a.a} 1/rad, α0 = {a.alpha0_deg}°, α_s = {a.stall_deg}°, "
          f"C_D90 = {a.cd90}, ζ = {ZETA}")
    print(f"  equilibrium: C_L0 = {a.cl_trim:.4f}, C_D0 = {a.cd0:.5f}, k = {a.k:.5f}, "
          f"L/D = {a.cl_trim / a.coeffs(a.alpha0)[1]:.6f}")
    cl_max = max(a.coeffs(math.radians(d / 10))[0] for d in range(0, 300))
    print(f"  C_L,max / C_L0 = {cl_max / a.cl_trim:.3f}")

    print("\n0) Barba limit: path v0 = 40 m/s, first 10 τ, distance from the Cartesian Barba model")
    from scipy.integrate import solve_ivp

    def barba(tau, w):
        z = math.hypot(w[0], w[1])
        return [-z * (w[0] / a.ld + w[1]), -1.0 - z * (w[1] / a.ld - w[0])]

    ref = solve_ivp(barba, (0.0, 10.0), [40.0 / V_T, 0.0], method="DOP853", rtol=1e-12, atol=1e-12,
                    dense_output=True)
    tt = np.linspace(0.0, 10.0, 2001)
    for om in (20, 200, 2000):
        s = simulate(40.0, om, ZETA, a, V_T, 10.0, rtol=1e-10)
        gap = np.max(np.hypot(*(s.sol(tt)[:2] - ref.sol(tt)))) * V_T
        print(f"  Ω = {om:5d}: largest velocity difference {gap:.4f} m/s")

    print("\n1) Convergence to the Barba limit: first boundary v_b,1(Ω)")
    with Pool(min(16, len(OMEGAS_FIRST))) as pool:
        firsts = pool.map(_first, OMEGAS_FIRST)
    for om, vb in zip(OMEGAS_FIRST, firsts):
        print(f"  Ω = {om:5d} (pitch period ≈ {2 * math.pi * V_T / (om * 9.81):6.3f} s): "
              f"v_b,1 = {vb:.6f} m/s,  difference from Barba {vb - BARBA[0]:+.5f}")
    ok = [(om, vb - BARBA[0]) for om, vb in zip(OMEGAS_FIRST, firsts) if om >= 100 and vb > BARBA[0]]
    slope = np.polyfit(np.log([o for o, _ in ok]), np.log([d for _, d in ok]), 1)[0]
    print(f"  log-log slope for Ω ≥ 100: {slope:.3f}")

    print("\n2) Apex behaviour near the boundary (δ = ∓1e-6 m/s)")
    tops = {}
    for om in (20, 50, 200, 1000):
        vb = firsts[OMEGAS_FIRST.index(om)]
        tops[om] = near_boundary(om, vb)
        for r in tops[om]:
            side = "below" if r["sign"] < 0 else "above"
            print(f"  Ω = {om:5d}, side of the boundary: {side}: minimum speed {r['z_min'] * V_T:7.4f} m/s (τ = {r['tau_min']:.3f}),"
                  f" then α - α0 = {r['alpha_at_min']:+7.2f}°, pitch angle ϑ = {r['theta_at_min']:7.2f}°,"
                  f" largest |α - α0| up to then = {r['max_abs_dalpha']:6.2f}°")

    print(f"\n3) Sensitivity: first boundary at Ω = {SENS_OMEGA:.0f}")
    cases = [("base", ZETA, {}), ("ζ = 0.3", 0.3, {}), ("ζ = 0.7", 0.7, {}),
             ("α_s = 12°", ZETA, {"stall_deg": 12.0}), ("α_s = 16°", ZETA, {"stall_deg": 16.0}),
             ("C_D90 = 1.5", ZETA, {"cd90": 1.5}), ("C_D90 = 2.5", ZETA, {"cd90": 2.5}),
             ("α0 = 4°", ZETA, {"alpha0_deg": 4.0}), ("α0 = 8°", ZETA, {"alpha0_deg": 8.0}),
             ("a = 4.5", ZETA, {"a": 4.5}), ("a = 6.5", ZETA, {"a": 6.5})]
    with Pool(len(cases)) as pool:
        sens = pool.map(_sens, cases)
    for label, vb in sens:
        print(f"  {label:12s}: v_b,1 = {vb:.4f} m/s (difference from Barba {vb - BARBA[0]:+.3f})")

    print(f"\n4) Map: {len(V_GRID)} speeds × {len(OMEGAS)} stiffness values")
    jobs = [(float(v), float(om)) for om in OMEGAS for v in V_GRID]
    with Pool(16) as pool:
        flat = pool.map(_cell, jobs, chunksize=8)
    grid = np.array(flat, dtype=int).reshape(len(OMEGAS), len(V_GRID))
    for om, row in zip(OMEGAS, grid):
        n_s = int(np.sum(row == SUSTAINED))
        n_b = int(np.sum(row == UNDECIDED))
        regular = row[(row != SUSTAINED) & (row != UNDECIDED)]
        print(f"  Ω = {om:4d}: sustained looping {n_s:3d}, not settled {n_b:3d}, number of loops {regular.min() if len(regular) else '-'}"
              f"–{regular.max() if len(regular) else '-'}")
    np.savez(DATA, grid=grid, v=V_GRID, omegas=np.array(OMEGAS), om_first=np.array(OMEGAS_FIRST),
             firsts=np.array(firsts), slope=slope)
    print("\n5) Rate of sustained looping: Ω = 10, v0 = 50 m/s, window τ = 50–150")
    sol = simulate(50.0, 10.0, ZETA, a, V_T, 150.0, rtol=1e-11)
    tt = np.linspace(50.0, 150.0, 200001)
    wx, wy = sol.sol(tt)[:2]
    v = V_T * np.hypot(wx, wy)
    turns = abs(loop_index(sol, 150.0, a) - loop_index(sol, 50.0, a))
    dx, dy = (float(np.sum((w[1:] + w[:-1]) / 2) * (tt[1] - tt[0])) for w in (wx, wy))
    print(f"  one net nose turn every {100.0 * V_T / 9.81 / turns:.1f} s; speed {v.min():.2f}–{v.max():.1f} m/s; glide ratio of the window {dx / -dy:.2f}")
    print(f"\ncomputation time {time.time() - t0:.0f} s")


def draw():
    from matplotlib.colors import BoundaryNorm, ListedColormap

    d = np.load(DATA)
    grid, v, omegas = d["grid"], d["v"], d["omegas"]
    n_max = int(grid[(grid != SUSTAINED) & (grid != UNDECIDED)].max())
    reds = ["#fbeae8", "#f2c5bf", "#e5978f", "#d3665f", "#ba3735", "#94171b", "#65080d"]
    ramp = reds[: n_max + 1]
    colors = ["#d9d8d4"] + ramp + ["#2b2b2b"]  # not settled, 0..n_max, sustained
    shown = np.where(grid == UNDECIDED, -1, np.where(grid == SUSTAINED, n_max + 1, grid))
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-1.5, n_max + 2.5), cmap.N)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.55})
    dv = v[1] - v[0]
    v_edges = np.append(v - dv / 2, v[-1] + dv / 2)
    lo = np.log(omegas)
    mids = (lo[:-1] + lo[1:]) / 2
    o_edges = np.exp(np.concatenate([[lo[0] - (mids[0] - lo[0])], mids, [lo[-1] + (lo[-1] - mids[-1])]]))
    im = ax.pcolormesh(v_edges, o_edges, shown, cmap=cmap, norm=norm, shading="flat")
    ax.set_yscale("log")
    for b in BARBA:
        if v[0] < b < v[-1]:
            ax.plot([b, b], [o_edges[-1] * 1.02, o_edges[-1] * 1.35], color=INK, linewidth=1.6,
                    clip_on=False, solid_capstyle="butt")
    ax.text(v[0], o_edges[-1] * 1.45, "Barba (Ω = ∞) boundaries ▾", color=INK, fontsize=8, va="bottom")
    ax.set_ylim(o_edges[0], o_edges[-1])
    ax.grid(False)
    ax.set_xlabel("Initial speed $v_0$ (m/s), $\\theta_0$ = 0")
    ax.set_ylabel("Pitch stiffness Ω  (log)")
    sec = ax.secondary_yaxis("right", functions=(lambda o: 2 * math.pi * V_T / (9.81 * np.asarray(o)),
                                                 lambda T: 2 * math.pi * V_T / (9.81 * np.asarray(T))))
    sec.set_ylabel("pitch oscillation period (s)", color=INK_2)
    sec.set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
    sec.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    sec.tick_params(colors=INK_2)
    ax.set_title("Number of loops against pitch stiffness", pad=40)
    cb = fig.colorbar(im, ax=ax, ticks=np.arange(-1, n_max + 2), fraction=0.05, pad=0.16)
    cb.ax.set_yticklabels(["not settled"] + [str(i) for i in range(n_max + 1)] + ["sustained"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0)

    om_f, firsts = d["om_first"], d["firsts"]
    diff = firsts - BARBA[0]
    keep = diff > 0
    bx.loglog(om_f[keep], diff[keep], color="#b3151b", marker="o")
    fit_x = om_f[om_f >= 100]
    c = np.exp(np.mean(np.log(diff[om_f >= 100]) - float(d["slope"]) * np.log(fit_x)))
    xx = np.array([50.0, 3000.0])
    bx.loglog(xx, c * xx ** float(d["slope"]) * 0.7, color=INK_2, linestyle="--", linewidth=1.0,
              label=f"slope {float(d['slope']):.2f}")
    bx.set_xlabel("Pitch stiffness Ω")
    bx.set_ylabel("$v_{b,1}(\\Omega) - v_{b,1}$(Barba)   (m/s)")
    bx.set_title("The first boundary approaches Barba", pad=40)
    coef = float(np.mean(diff[om_f >= 500] * om_f[om_f >= 500]))
    bx.text(0.05, 0.06, f"for large Ω the difference ≈ {coef:.0f} / Ω  m/s", transform=bx.transAxes, color=INK_2, fontsize=9)
    bx.legend(loc="upper right", fontsize=9)
    save(fig, "exp12_pitch_map.png")


PATH_V0 = 47.0
PATH_CASES = [("Barba (Ω = ∞)", None, "#0b0b0b"), ("Ω = 200", 200.0, "#8f8f8f"),
              ("Ω = 50", 50.0, "#b3151b"), ("Ω = 10", 10.0, "#b3151b")]
PATH_T = 30.0  # s


def path(om, v0=PATH_V0, t_end=PATH_T):
    """(t, x, y, α - α0) in physical units (s, m, m, degrees)."""
    from scipy.integrate import cumulative_trapezoid, solve_ivp

    tau_end = t_end * 9.81 / V_T
    tau = np.linspace(0.0, tau_end, 30001)
    if om is None:
        def barba(t, w):
            z = math.hypot(w[0], w[1])
            return [-z * (w[0] / AERO.ld + w[1]), -1.0 - z * (w[1] / AERO.ld - w[0])]

        sol = solve_ivp(barba, (0.0, tau_end), [v0 / V_T, 0.0], method="DOP853", rtol=1e-12, atol=1e-12,
                        dense_output=True)
        wx, wy = sol.sol(tau)
        da = np.zeros_like(tau)
    else:
        sol = simulate(v0, om, ZETA, AERO, V_T, tau_end, rtol=1e-10)
        wx, wy, th, _ = sol.sol(tau)
        da = np.degrees((th - np.arctan2(wy, wx) - AERO.alpha0 + np.pi) % (2 * np.pi) - np.pi)
    length = V_T**2 / 9.81
    x = cumulative_trapezoid(wx, tau, initial=0.0) * length
    y = cumulative_trapezoid(wy, tau, initial=0.0) * length
    return tau * V_T / 9.81, x, y, da


TOP_T = 10.0   # s, near the apex
LONG_T = 150.0  # s, long path


def draw_paths():
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15.0, 4.6), gridspec_kw={"width_ratios": [1.0, 1.0, 1.5]})
    for label, om, color in PATH_CASES[:3]:
        t, x, y, da = path(om, t_end=TOP_T)
        ax.plot(x, y, color=color, linewidth=1.6, label=label)
        if om is not None:
            bx.plot(t, da, color=color, linewidth=1.4, label=label)
    ax.plot([0], [0], "o", color=INK, markersize=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("horizontal distance x (m)")
    ax.set_ylabel("change in height y (m)")
    ax.set_title(f"At the apex: $v_0$ = {PATH_V0:.0f} m/s, first {TOP_T:.0f} s")
    ax.legend(loc="lower right", fontsize=9)
    bx.axhline(0.0, color=GRID, linewidth=1.0)
    bx.set_xlabel("time t (s)")
    bx.set_ylabel("$\\alpha - \\alpha_0$ (°)")
    bx.set_title("The nose lags the velocity")
    bx.set_ylim(-185, 185)
    bx.set_yticks([-180, -90, 0, 90, 180])
    bx.legend(loc="lower left", fontsize=9)

    for label, om, color in (PATH_CASES[0], PATH_CASES[3]):
        t, x, y, _ = path(om, t_end=LONG_T)
        cx.plot(x, y, color=color, linewidth=1.4, label=f"{label}: {LONG_T:.0f} s: {y[-1]:.0f} m")
    cx.plot([0], [0], "o", color=INK, markersize=5)
    cx.set_ylim(-520, 200)
    cx.text(0.02, 0.03, "axes have different scales", transform=cx.transAxes, color=INK_2, fontsize=8)
    cx.set_xlabel("horizontal distance x (m)")
    cx.set_ylabel("change in height y (m)")
    cx.set_title(f"Soft pitch: sustained looping (first {LONG_T:.0f} s)")
    cx.legend(loc="upper right", fontsize=9)
    save(fig, "exp12_paths.png")


def main():
    setup_style()
    if "--plot-only" not in sys.argv:
        compute()
    draw()
    draw_paths()


if __name__ == "__main__":
    sys.exit(main())
