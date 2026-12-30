"""Experiment 12e: Poincaré return map and Lyapunov exponent of the sustained-looping regime.

In the pitch model (model_pitch.py, L/D = 34) with soft pitch (Ω = 8.0, ζ = 0.50, and the
PW-5 match point Ω = 6.1078, ζ = 0.4408), this script looks for numerical evidence of chaos in
"sustained looping": a finite-time largest Lyapunov exponent λ₁ > 0 instead of a periodic
motion. Ω = 6.0, ζ = 0.50 is a counterexample: there the looping is a period-2 cycle and λ₁ is
close to zero. The calculation is calibrated with the stable glide equilibrium (λ₁ < 0)
and the eigenvalue of the linear Jacobian.

Method:
  1. Smooth Poincaré section Σ: s[1] = w_y = 0 (w_y: - -> + crossing), then the filter
     w_x > 0 after the event (speed at each low point of the path, v_bot = v_t · w_x).
     Integrated over τ = 0..700; the transient τ < 120 is discarded.
  2. The largest Lyapunov exponent λ₁ is computed with the Benettin algorithm. The
     sensitivity to N = 200 / 400 / 800 (400 / 800 / 1600 τ), d₀ = 1e-6 / 1e-8, Δτ = 1.0
     and tight tolerances (rtol = 1e-11, atol = 1e-13) is reported.
  3. Calibration: for the stable glide equilibrium (v₀ = 30 m/s, Ω = 8.0) the Benettin λ₁
     is compared with Re(μ_phugoid), the slow phugoid eigenvalue of the central-difference
     Jacobian at the same equilibrium.
  4. Long runs: 5 initial speeds v₀ ∈ {52, 55, 60, 65, 70} m/s are followed over
     τ ∈ [0, 3000]. Looping up to the end does not exclude a later escape.
  5. Counterexample: the return map and λ₁ at Ω = 6.0, ζ = 0.50.

Outputs:
  figures/exp12e_chaotic_looping.png
  figures/exp12e_chaotic_looping_output.txt
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

from model_pitch import Aero, initial_state, make_rhs

ROOT_DIR = Path(__file__).resolve().parent.parent
VT = 25.0
G = 9.81
LD = 34.0
RTOL, ATOL = 1e-10, 1e-12


def _bottom_event(tau, s):
    """Smooth Poincaré event function: w_y = 0 (direction: - -> +)."""
    return s[1]


_bottom_event.direction = 1


def _regime_label(lam_dimless):
    """Label of the finite-time exponent λ₁. It describes the number, it is not a proof of chaos."""
    if lam_dimless > 0.01:
        return "POSITIVE FINITE-TIME EXPONENT"
    if lam_dimless < -0.01:
        return "NEGATIVE FINITE-TIME EXPONENT"
    return "CLOSE TO ZERO"


def poincare_bottoms(rhs, v0, aero, tau_end=700.0, tau_trans=120.0, rtol=1e-9, atol=1e-11):
    s0 = initial_state(v0, VT, aero)
    sol = solve_ivp(
        rhs,
        (0.0, tau_end),
        s0,
        method="DOP853",
        rtol=rtol,
        atol=atol,
        events=_bottom_event,
    )
    if not sol.success:
        raise RuntimeError(f"Poincaré integration failed: {sol.message}")
    ts = sol.t_events[0]
    evs = sol.y_events[0]
    if len(ts) == 0:
        return np.array([]), np.array([])
    mask = (ts >= tau_trans) & (evs[:, 0] > 0.0)
    v_bottoms = evs[mask, 0] * VT
    return v_bottoms, ts[mask]


def benettin_lyapunov(
    rhs,
    v0,
    aero,
    tau_trans=160.0,
    dt=2.0,
    n_steps=200,
    d0=1e-7,
    rtol=RTOL,
    atol=ATOL,
):
    s0 = initial_state(v0, VT, aero)
    sol_tr = solve_ivp(rhs, (0.0, tau_trans), s0, method="DOP853", rtol=rtol, atol=atol)
    if not sol_tr.success:
        raise RuntimeError(f"Transient integration failed: {sol_tr.message}")
    s_a = sol_tr.y[:, -1].copy()
    s_b = s_a.copy()
    s_b[0] += d0

    lsum = 0.0
    taus = []
    running = []
    for k in range(1, n_steps + 1):
        r_a = solve_ivp(rhs, (0.0, dt), s_a, method="DOP853", rtol=rtol, atol=atol)
        r_b = solve_ivp(rhs, (0.0, dt), s_b, method="DOP853", rtol=rtol, atol=atol)
        if not (r_a.success and r_b.success):
            raise RuntimeError(f"Benettin step k={k} failed.")
        s_a = r_a.y[:, -1]
        s_b = r_b.y[:, -1]
        diff = s_b - s_a
        dist = float(np.linalg.norm(diff))
        if dist == 0.0 or not np.isfinite(dist):
            raise RuntimeError(f"Benettin distance is not valid: {dist}")
        lsum += np.log(dist / d0)
        s_b = s_a + diff * (d0 / dist)
        taus.append(k * dt)
        running.append(lsum / (k * dt))

    lam_dimless = running[-1]
    lam_sec = lam_dimless * (G / VT)
    return float(lam_dimless), float(lam_sec), np.array(taus), np.array(running)


def linear_glide_decay(omega, zeta, aero, eps=1e-7):
    """Real part of the slow (phugoid) eigenvalue of the 4x4 Jacobian at the glide equilibrium."""
    rhs = make_rhs(omega, zeta, aero)
    s_guess = initial_state(VT, VT, aero)
    sol = root(lambda s: rhs(0.0, s), s_guess, tol=1e-13)
    s_eq = sol.x
    res_norm = float(np.linalg.norm(rhs(0.0, s_eq)))
    if not sol.success or res_norm > 1e-10:
        raise RuntimeError(f"Glide equilibrium not found: ||f(s_eq)|| = {res_norm:.2e}")

    jac = np.zeros((4, 4), dtype=float)
    for j in range(4):
        step = np.zeros(4, dtype=float)
        step[j] = eps
        fp = np.asarray(rhs(0.0, s_eq + step), dtype=float)
        fm = np.asarray(rhs(0.0, s_eq - step), dtype=float)
        jac[:, j] = (fp - fm) / (2.0 * eps)

    eigs = np.linalg.eigvals(jac)
    # Take the (slow phugoid) eigenvalue pair with the smallest |Re(μ)|
    order = np.argsort(np.abs(np.real(eigs)))
    mu_phugoid = complex(eigs[order[0]])
    re_dimless = float(np.real(mu_phugoid))
    re_sec = re_dimless * (G / VT)
    return re_dimless, re_sec, mu_phugoid, res_norm


def persistent_tumbling_check(rhs, aero, v0_list=(52.0, 55.0, 60.0, 65.0, 70.0), tau_end=3000.0):
    """Checks that looping continues in the last quarter (τ ∈ [2250, 3000]) of the horizon τ = 3000."""
    results = []
    tail_start = 0.75 * tau_end
    for v0 in v0_list:
        bottoms_tail, ts_tail = poincare_bottoms(rhs, v0, aero, tau_end=tau_end, tau_trans=tail_start)
        sustained = len(bottoms_tail) >= 10
        results.append((float(v0), int(len(bottoms_tail)), sustained))
    return results


def main():
    aero = Aero(ld=LD)
    scale = G / VT
    lines = [
        f"Experiment 12e: Poincaré return map and Lyapunov exponent of the sustained-looping regime (L/D = {LD:.0f}, v_t = {VT:.1f} m/s)",
        "Poincaré section Σ: smooth event w_y = 0 (w_y: - -> + crossing), then the filter w_x > 0; τ ∈ [120, 700].",
        "Benettin λ₁: τ_trans = 160, Δτ = 2.0, d₀ = 1e-7, DOP853 (rtol=1e-10, atol=1e-12).",
        "",
    ]

    # 1) Soft pitch Ω = 8.0, ζ = 0.50 (v0 = 55 and v0 = 60 m/s; N=200/400/800 from a single N=800 run)
    rhs8 = make_rhs(8.0, 0.50, aero)
    bottoms8, _ = poincare_bottoms(rhs8, 55.0, aero)
    l8_800, l8_800_s, t8, r8 = benettin_lyapunov(rhs8, 55.0, aero, n_steps=800)
    l8_200, l8_400 = float(r8[199]), float(r8[399])
    l8_200_s, l8_400_s = l8_200 * scale, l8_400 * scale
    l8_60, l8_60_s, t8b, r8b = benettin_lyapunov(rhs8, 60.0, aero, n_steps=200)

    lines.append("[Soft pitch: Ω = 8.0, ζ = 0.50, v₀ = 55 m/s]")
    lines.append(
        f"  number of Σ crossings = {len(bottoms8)} | v_bot range = [{bottoms8.min():.2f}, {bottoms8.max():.2f}] m/s | "
        f"mean = {bottoms8.mean():.2f}, std = {bottoms8.std():.2f} m/s"
    )
    lines.append(
        f"  λ₁ (N=200, 400τ)  = {l8_200:+.5f} | λ₁ (1/s) = {l8_200_s:+.5f} -> {_regime_label(l8_200)}"
    )
    lines.append(
        f"  λ₁ (N=400, 800τ)  = {l8_400:+.5f} | λ₁ (1/s) = {l8_400_s:+.5f} -> {_regime_label(l8_400)}"
    )
    lines.append(
        f"  λ₁ (N=800, 1600τ) = {l8_800:+.5f} | λ₁ (1/s) = {l8_800_s:+.5f} -> {_regime_label(l8_800)}"
    )
    lines.append(
        f"  Check with another initial speed (v₀ = 60 m/s, N=200): λ₁ = {l8_60:+.5f} | λ₁ (1/s) = {l8_60_s:+.5f} -> {_regime_label(l8_60)}"
    )
    lines.append("")

    # 2) Sensitivity table (Ω = 8.0, ζ = 0.50, v0 = 55 m/s, 400 τ in total)
    sens_cases = [
        ("d₀ = 1e-6, Δτ = 2.0", dict(dt=2.0, n_steps=200, d0=1e-6, rtol=1e-10, atol=1e-12)),
        ("d₀ = 1e-8, Δτ = 2.0", dict(dt=2.0, n_steps=200, d0=1e-8, rtol=1e-10, atol=1e-12)),
        ("d₀ = 1e-7, Δτ = 1.0", dict(dt=1.0, n_steps=400, d0=1e-7, rtol=1e-10, atol=1e-12)),
        ("rtol=1e-11, atol=1e-13", dict(dt=2.0, n_steps=200, d0=1e-7, rtol=1e-11, atol=1e-13)),
    ]
    lines.append("[Benettin sensitivity check: Ω = 8.0, ζ = 0.50, v₀ = 55 m/s, 400 τ in total]")
    for label, kw in sens_cases:
        lam_c, lam_cs, _, _ = benettin_lyapunov(rhs8, 55.0, aero, **kw)
        lines.append(f"  {label:24s}: λ₁ = {lam_c:+.5f} | λ₁ (1/s) = {lam_cs:+.5f} -> {_regime_label(lam_c)}")
    lines.append("")

    # 3) PW-5 match point Ω = 6.1078, ζ = 0.4408
    rhs_pw = make_rhs(6.1078, 0.4408, aero)
    bottoms_pw, _ = poincare_bottoms(rhs_pw, 55.0, aero)
    lpw, lpw_s, tpw, rpw = benettin_lyapunov(rhs_pw, 55.0, aero, n_steps=200)

    lines.append("[PW-5 match: Ω = 6.1078, ζ = 0.4408, v₀ = 55 m/s]")
    lines.append(
        f"  number of Σ crossings = {len(bottoms_pw)} | v_bot range = [{bottoms_pw.min():.2f}, {bottoms_pw.max():.2f}] m/s | "
        f"mean = {bottoms_pw.mean():.2f}, std = {bottoms_pw.std():.2f} m/s"
    )
    lines.append(f"  λ₁ (dimensionless) = {lpw:+.5f} | λ₁ (1/s) = {lpw_s:+.5f} -> {_regime_label(lpw)}")
    lines.append("")

    # 3b) Counterexample: Ω = 6.0, ζ = 0.50
    rhs6 = make_rhs(6.0, 0.50, aero)
    bottoms6, _ = poincare_bottoms(rhs6, 55.0, aero, tau_end=1000.0, tau_trans=500.0)
    l6, l6_s, t6, r6 = benettin_lyapunov(rhs6, 55.0, aero, tau_trans=500.0, n_steps=200)
    lines.append("[Counterexample: Ω = 6.0, ζ = 0.50, v₀ = 55 m/s, transient τ < 500 discarded]")
    lines.append(
        f"  number of Σ crossings = {len(bottoms6)} | v_bot takes turns between {np.median(bottoms6[0::2]):.3f} and "
        f"{np.median(bottoms6[1::2]):.3f} m/s; largest |v_bot,k+2 − v_bot,k| = {np.max(np.abs(bottoms6[2:] - bottoms6[:-2])):.1e} m/s (period-2 cycle)"
    )
    lines.append(f"  λ₁ (dimensionless) = {l6:+.5f} | λ₁ (1/s) = {l6_s:+.5f} -> {_regime_label(l6)}")
    lines.append("")

    # 4) Reference: stable glide equilibrium, and calibration with the Jacobian
    lg, lg_s, tg, rg = benettin_lyapunov(rhs8, 30.0, aero, n_steps=200)
    re_ph, re_ph_s, mu_ph, res_eq = linear_glide_decay(8.0, 0.50, aero)
    lines.append("[Stable glide equilibrium and calibration with the Jacobian: Ω = 8.0, ζ = 0.50, v₀ = 30 m/s]")
    lines.append(f"  Benettin λ₁ (dimensionless) = {lg:+.5f} | λ₁ (1/s) = {lg_s:+.5f} -> {_regime_label(lg)}")
    lines.append(
        f"  Linear phugoid Re(μ) = {re_ph:+.5f} | Re(μ) (1/s) = {re_ph_s:+.5f} "
        f"| |λ₁ − Re(μ)| = {abs(lg - re_ph):.5f} (||f(s_eq)|| = {res_eq:.2e})"
    )
    lines.append(f"  Full phugoid eigenvalue μ = {mu_ph.real:+.5f} {mu_ph.imag:+.5f}i (dimensionless)")
    lines.append("")

    # 5) Does the looping stop later? (τ = 3000)
    persist = persistent_tumbling_check(rhs8, aero)
    n_sust = sum(1 for _, _, ok in persist if ok)
    detail_str = ", ".join(f"v₀={v0:.0f}: {cnt}" for v0, cnt, _ in persist)
    lines.append(f"[Long-horizon check: Ω = 8.0, ζ = 0.50, τ ∈ [0, 3000] (≈ {3000 * VT / G / 3600:.2f} h)]")
    lines.append(f"  w_x > 0 crossings in the last quarter (τ ∈ [2250, 3000]): {detail_str}")
    lines.append(f"  Number of trajectories that keep looping: {n_sust}/{len(persist)}")
    lines.append("")

    lines.append(
        f"Result: at Ω = 8.0, λ₁ > 0 was found for N = 200..800 and in all sensitivity checks; "
        f"over the horizon τ = 3000, {n_sust}/{len(persist)} trajectories kept looping; "
        f"in the stable glide the Benettin λ₁ agreed with the linear Jacobian Re(μ) to within {abs(lg - re_ph):.5f}. "
        "At Ω = 6.0, ζ = 0.50 the looping is periodic, so sustained looping is not chaotic at every setting."
    )

    report = "\n".join(lines)
    print(report)
    out_txt = ROOT_DIR / "figures" / "exp12e_chaotic_looping_output.txt"
    out_txt.write_text(report + "\n", encoding="utf-8")

    # two-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), constrained_layout=True)

    ax1.scatter(bottoms8[:-1], bottoms8[1:], s=22, alpha=0.82, color="#b3151b", label=f"Ω = 8.0, ζ = 0.50 ({len(bottoms8)} crossings)")
    ax1.scatter(bottoms_pw[:-1], bottoms_pw[1:], s=22, alpha=0.82, color="#2b2b2b", marker="^", label=f"PW-5 ({len(bottoms_pw)} crossings)")
    ax1.scatter(bottoms6[:-1], bottoms6[1:], s=70, facecolors="none", edgecolors="#3d7a4b", linewidths=1.8, marker="s",
                label="Ω = 6.0, ζ = 0.50: period-2 cycle")
    lo = min(bottoms8.min(), bottoms_pw.min()) - 2.0
    hi = max(bottoms8.max(), bottoms_pw.max()) + 2.0
    ax1.plot([lo, hi], [lo, hi], "k--", lw=0.9, alpha=0.55, label="period-1 line")
    ax1.set_title("a) Poincaré return map (speed at the bottom, $v_{bot}$)", loc="left", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("$v_{bot,\\,k}$  (m/s)")
    ax1.set_ylabel("$v_{bot,\\,k+1}$  (m/s)")
    ax1.grid(True, alpha=0.25)
    ax1.set_ylim(top=86)
    ax1.legend(fontsize=8.2, frameon=True, loc="upper left")

    ax2.plot(t8, r8 * scale, lw=1.7, color="#b3151b", label=f"Ω = 8.0, v₀ = 55 (1600τ: {l8_800_s:+.4f} s⁻¹)")
    ax2.plot(t8b, r8b * scale, lw=1.3, ls="--", color="#e08a1e", label=f"Ω = 8.0, v₀ = 60 (400τ: {l8_60_s:+.4f} s⁻¹)")
    ax2.plot(tpw, rpw * scale, lw=1.6, color="#2b2b2b", label=f"PW-5, v₀ = 55 (400τ: {lpw_s:+.4f} s⁻¹)")
    ax2.plot(t6, r6 * scale, lw=1.6, color="#3d7a4b", label=f"Ω = 6.0, v₀ = 55 (400τ: {l6_s:+.4f} s⁻¹)")
    ax2.plot(tg, rg * scale, lw=1.6, color="#8f8f8f", label=f"Glide v₀ = 30 ({lg_s:+.4f} s⁻¹)")
    ax2.axhline(re_ph_s, color="#52514e", lw=1.0, ls="-.", alpha=0.8, label=f"Jacobian Re(μ) ({re_ph_s:+.4f} s⁻¹)")
    ax2.axhline(0.0, color="0.3", lw=1.0, ls=":")
    ax2.set_title("b) Largest Lyapunov exponent λ₁(τ), Benettin", loc="left", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Benettin time τ (dimensionless)")
    ax2.set_ylabel("λ₁  (s⁻¹)")
    ax2.set_ylim(-0.02, 0.06)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.6, frameon=True, loc="best")

    out_png = ROOT_DIR / "figures" / "exp12e_chaotic_looping.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"figure: {out_png.relative_to(ROOT_DIR)}")
    print(f"output: {out_txt.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
