"""Experiment 14: shooting method with an independent stopping rule in the pitch model.

Combines the pitch dynamics of Experiment 12 with the shooting method of Experiment 13.
Miss function χ_pitch(v0; Ω): signed horizontal speed w_x at the first apex (w_y crossing
+ -> -) of a glider that starts at θ0 = 0 with speed v0 and the equilibrium angle of attack α0.
If it loops, χ < 0; if not, χ > 0; the root is v_{b,1}(Ω).

Numerical details:
  1. Independent starting interval and stopping rule: bisection and secant do NOT use the
     known v_ref. They start from the closed-form estimate v_est = v_b(∞) + A/Ω, use the
     interval [v_est − 2.35, v_est + 2.65] and stop with their own criteria:
       * bisection : 0.5 * (hi - lo) < GOAL
       * secant    : |x_k - x_{k-1}| < GOAL  and  |χ(x_k)| < FTOL
  2. Separate, tighter reference: brentq (xtol=1e-12, rtol=1e-13) + DOP853
     (rtol=1e-12, atol=1e-14).
  3. Radau ↔ DOP853 cross-check (Ω = 100 and Ω = 200): both solvers are run with their own
     secant shooting (rtol=1e-10, atol=1e-12), and |v_Radau − v_DOP853|, nfev and the
     wall-clock time are compared.

Outputs:
  figures/exp14_pitch_shooting.png
  figures/exp14_output.txt
"""

from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from model_pitch import Aero, initial_state, make_rhs

ROOT_DIR = Path(__file__).resolve().parent.parent
VT = 25.0
LD = 34.0
ZETA = 0.5
V_B_INF = 44.9883440736  # Barba (Ω -> ∞) first boundary, m/s (Experiments 11b/13)
A_CLOSED = 142.29        # closed-form shift coefficient of Experiment 12d, m/s
GOAL = 1e-9             # m/s (independent step target)
FTOL = 1e-10             # tolerance of the miss function (in units of z)
OMEGA_LIST = (200.0, 100.0, 50.0, 25.0)


def apex(tau, s):
    return s[1]


apex.direction = -1
apex.terminal = True
COUNTER = {"nfev": 0, "rhs": 0}  # nfev as SciPy reports it; rhs: every call, with the Jacobian calls of Radau


def _default_solver(omega):
    return "Radau" if omega >= 100.0 else "DOP853"


def g_pitch(v0, omega, zeta=ZETA, aero=None, rhs=None, method=None, rtol=1e-10, atol=1e-12):
    """Signed horizontal speed at the first apex (in units of z)."""
    if not (np.isfinite(v0) and v0 > VT and np.isfinite(omega) and omega > 0):
        raise ValueError(f"Start is not valid: v0={v0}, omega={omega}")
    if aero is None:
        aero = Aero(ld=LD)
    if rhs is None:
        rhs = make_rhs(omega, zeta, aero)
    if method is None:
        method = _default_solver(omega)
    s0 = initial_state(v0, VT, aero)

    def counted(tau, s):
        COUNTER["rhs"] += 1
        return rhs(tau, s)

    sol = solve_ivp(
        counted,
        (0.0, 12.0),
        s0,
        method=method,
        rtol=rtol,
        atol=atol,
        events=apex,
    )
    if not sol.success or sol.status != 1 or len(sol.y_events[0]) == 0:
        raise RuntimeError(f"Ω={omega}, v0={v0:.6f}: apex event not found (status={sol.status}).")
    COUNTER["nfev"] += sol.nfev
    val = float(sol.y_events[0][0][0])
    if not np.isfinite(val):
        raise RuntimeError(f"Ω={omega}, v0={v0:.6f}: apex value is not finite.")
    return val


def estimate_interval(omega, aero=None, rhs=None, method=None, rtol=1e-10, atol=1e-12):
    """Builds an interval with a sign change from the closed-form A/Ω estimate only, without v_ref."""
    v_est = V_B_INF + A_CLOSED / omega
    lo = max(VT + 1.0, v_est - 2.35)
    hi = v_est + 2.65
    glo = g_pitch(lo, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
    ghi = g_pitch(hi, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
    if np.sign(glo) == np.sign(ghi):
        # automatic widening
        for pad in (4.0, 7.0, 12.0):
            lo_t = max(VT + 1.0, v_est - pad)
            hi_t = v_est + pad
            g_lo_t = g_pitch(lo_t, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
            g_hi_t = g_pitch(hi_t, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
            if np.sign(g_lo_t) != np.sign(g_hi_t):
                return lo_t, hi_t
        raise RuntimeError(f"Ω = {omega}: no interval with a sign change was found.")
    return lo, hi


def reference_boundary(omega, aero, rhs, method="DOP853", rtol=1e-12, atol=1e-14):
    """Independent brentq reference v_{b,1}(Ω) with tight tolerances."""
    lo, hi = estimate_interval(omega, aero, rhs, method=method, rtol=rtol, atol=atol)
    val = brentq(
        lambda v: g_pitch(v, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol),
        lo,
        hi,
        xtol=1e-12,
        rtol=1e-13,
        maxiter=100,
    )
    return float(val)


def bisection(lo, hi, omega, aero, rhs, method=None, rtol=1e-10, atol=1e-12):
    """Bisection without v_ref; stops on the half-width of the interval."""
    path_ = []
    glo = g_pitch(lo, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
    ghi = g_pitch(hi, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
    if np.sign(glo) == np.sign(ghi):
        raise RuntimeError(f"No sign change in the bisection interval: [{lo}, {hi}]")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gm = g_pitch(mid, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
        if np.sign(gm) == np.sign(glo):
            lo, glo = mid, gm
        else:
            hi = mid
        v = 0.5 * (lo + hi)
        path_.append(v)
        if 0.5 * (hi - lo) < GOAL:
            return v, path_
    raise RuntimeError(f"Bisection Ω={omega} did not converge.")


def secant(x0, x1, omega, aero, rhs, method=None, rtol=1e-10, atol=1e-12):
    """Secant without v_ref; stops when |x_k - x_{k-1}| < GOAL and |χ(x_k)| < FTOL."""
    path_ = []
    f0 = g_pitch(x0, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
    f1 = g_pitch(x1, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
    for _ in range(40):
        denom = f1 - f0
        if not np.isfinite(denom) or abs(denom) < 1e-15:
            raise RuntimeError(f"The secant denominator came close to zero: denom={denom}")
        x2 = x1 - f1 * (x1 - x0) / denom
        if not np.isfinite(x2) or x2 <= VT:
            raise RuntimeError(f"Secant produced a candidate that is not valid: x2={x2}")
        x0, f0, x1 = x1, f1, x2
        f1 = g_pitch(x1, omega, ZETA, aero, rhs, method=method, rtol=rtol, atol=atol)
        path_.append(x1)
        if abs(f1) == 0.0 or (abs(x1 - x0) < GOAL and abs(f1) < FTOL):
            return x1, path_
    raise RuntimeError(f"Secant Ω={omega} did not converge.")


def main():
    aero = Aero(ld=LD)
    rows_ = [
        f"Experiment 14: shooting method with an independent stopping rule in the pitch model (L/D = {LD:.0f}, ζ = {ZETA}, v_t = {VT:.1f} m/s)",
        f"Barba limit v_b(∞) = {V_B_INF:.8f} m/s; closed form of Experiment 12d A = {A_CLOSED:.2f} m/s",
        f"Independent stopping rule: bisection (hi-lo)/2 < {GOAL:.0e} m/s; secant |Δx| < {GOAL:.0e} m/s and |χ| < {FTOL:.0e}",
        "Independent reference: brentq (xtol=1e-12, rtol=1e-13) + DOP853 (rtol=1e-12, atol=1e-14)",
        "Test solvers: DOP853 (Ω < 100) / Radau (Ω ≥ 100), rtol=1e-10, atol=1e-12",
        "Starting interval (does not use v_ref): [v_est - 2.35, v_est + 2.65] m/s\n",
    ]

    shifts = []
    convergence_50 = None
    savings = []

    for omega in OMEGA_LIST:
        rhs = make_rhs(omega, ZETA, aero)
        # Independent reference with tight tolerances (brentq + DOP853 1e-12/1e-14)
        v_ref = reference_boundary(omega, aero, rhs, method="DOP853", rtol=1e-12, atol=1e-14)
        dv_measured = v_ref - V_B_INF
        v_est = V_B_INF + A_CLOSED / omega
        dv_est = A_CLOSED / omega
        shifts.append((omega, v_ref, dv_measured, dv_est, omega * dv_measured))

        lo, hi = max(VT + 1.0, v_est - 2.35), v_est + 2.65
        method_list = [
            ("bisection", lambda: bisection(lo, hi, omega, aero, rhs), 2),
            ("secant, from the interval ends", lambda: secant(lo, hi, omega, aero, rhs), 2),
            ("secant, from the A/Ω formula", lambda: secant(v_est, v_est + 0.05, omega, aero, rhs), 2),
        ]
        result_ = {}
        hdr = (
            f"Ω = {omega:5.1f} ({_default_solver(omega)}): v_b(Ω) = {v_ref:.10f} m/s | Δv = {dv_measured:.4f} m/s "
            f"| A/Ω estimate = {dv_est:.4f} m/s | Ω·Δv = {omega * dv_measured:.2f} m/s"
        )
        print(hdr, flush=True)
        rows_.append(hdr)
        for name_, fn, extra in method_list:
            COUNTER["nfev"] = COUNTER["rhs"] = 0
            v_last, path_ = fn()
            error = [abs(v - v_ref) for v in path_]
            result_[name_] = dict(error=error, calls=len(path_) + extra, nfev=COUNTER["nfev"], rhs=COUNTER["rhs"], extra=extra)
            line = (
                f"  {name_:28s}: {result_[name_]['calls']:3d} integrations, {result_[name_]['nfev']:7d} f calls, "
                f"last |v-v_ref| = {abs(v_last - v_ref):.2e} m/s"
            )
            print(line, flush=True)
            rows_.append(line)
        ratio_ = result_["bisection"]["nfev"] / result_["secant, from the A/Ω formula"]["nfev"]
        savings.append(ratio_)
        rows_.append(f"  Savings ratio (f calls, bisection / A/Ω secant): {ratio_:.2f}×")
        rows_.append("")
        if omega == 50.0:
            convergence_50 = result_

    # Radau ↔ DOP853 cross-check (independent secant runs, rtol=1e-10, atol=1e-12)
    rows_.append("[Radau ↔ DOP853 cross-check with independent secant runs (A/Ω start, rtol=1e-10, atol=1e-12)]")
    for omega in (100.0, 200.0):
        rhs = make_rhs(omega, ZETA, aero)
        v_est = V_B_INF + A_CLOSED / omega

        COUNTER["nfev"] = COUNTER["rhs"] = 0
        t0 = time.perf_counter()
        v_radau, path_r = secant(v_est, v_est + 0.05, omega, aero, rhs, method="Radau", rtol=1e-10, atol=1e-12)
        dt_r = time.perf_counter() - t0
        nfev_r, rhs_r = COUNTER["nfev"], COUNTER["rhs"]

        COUNTER["nfev"] = COUNTER["rhs"] = 0
        t0 = time.perf_counter()
        v_dop, path_d = secant(v_est, v_est + 0.05, omega, aero, rhs, method="DOP853", rtol=1e-10, atol=1e-12)
        dt_d = time.perf_counter() - t0
        nfev_d = COUNTER["nfev"]

        cross_line = (
            f"  Ω = {omega:5.1f}: v_Radau = {v_radau:.10f} ({len(path_r)+2} int, nfev {nfev_r}, all f calls {rhs_r}, {dt_r:.2f} s) | "
            f"v_DOP853 = {v_dop:.10f} ({len(path_d)+2} int, nfev {nfev_d}, {dt_d:.2f} s) | "
            f"|difference| = {abs(v_radau - v_dop):.2e} m/s"
        )
        print(cross_line, flush=True)
        rows_.append(cross_line)

    rows_.append("")
    rows_.append(
        f"Summary: for all Ω, the secant method started from the A/Ω estimate needed "
        f"{min(savings):.2f}–{max(savings):.2f} times fewer f calls than bisection."
    )
    rows_.append(
        "Note: the nfev counter reported by SciPy for Radau does not include the finite-difference calls for the Jacobian; 'all f calls' does."
    )

    text_ = "\n".join(rows_)
    print(text_)

    out_txt = ROOT_DIR / "figures" / "exp14_output.txt"
    out_txt.write_text(text_ + "\n", encoding="utf-8")

    # two-panel figure
    colour = {
        "bisection": "#7f8c8d",
        "secant, from the interval ends": "#2b2b2b",
        "secant, from the A/Ω formula": "#b3151b",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    for name_, d in convergence_50.items():
        x = np.arange(1, len(d["error"]) + 1) + d["extra"]
        ax1.semilogy(x, np.maximum(d["error"], 1e-12), "o-", ms=4, lw=1.7, color=colour[name_], label=name_)
    ax1.axhline(GOAL, color="0.3", lw=1, ls="--", label="step target (10⁻⁹ m/s)")
    ax1.set_title("a) Shooting with an independent stopping rule, Ω = 50", loc="left", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("number of integrations (χ calls)")
    ax1.set_ylabel("$|v - v_{ref}(\\Omega)|$  (m/s)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.2, frameon=True)

    inv_om = np.array([1.0 / k[0] for k in shifts])
    dv_meas = np.array([k[2] for k in shifts])
    xs = np.linspace(0.0, inv_om.max() * 1.12, 100)
    ax2.plot(xs, A_CLOSED * xs, "--", color="#2b2b2b", lw=1.8, label=f"Experiment 12d: A/Ω (A = {A_CLOSED:.2f} m/s)")
    ax2.plot(inv_om, dv_meas, "o", ms=7, color="#b3151b", zorder=5, label="Shooting method (DOP853 / Radau)")
    for om, _, dv, _, _ in shifts:
        ax2.annotate(
            f"Ω = {om:.0f}\n({dv:.2f} m/s)",
            xy=(1.0 / om, dv),
            xytext=(7, -2), va="top",
            textcoords="offset points",
            fontsize=8,
            color="#10202e",
        )
    ax2.set_title("b) Boundary shift and the 1/Ω law", loc="left", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("1 / Ω  (pitch compliance)")
    ax2.set_ylabel("$v_{b,1}(\\Omega) - v_{b,1}(\\infty)$  (m/s)")
    ax2.set_xlim(-0.002, 0.05)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2, frameon=True)

    out_png = ROOT_DIR / "figures" / "exp14_pitch_shooting.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"figure: {out_png.relative_to(ROOT_DIR)}")
    print(f"output: {out_txt.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
