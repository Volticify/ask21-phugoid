"""Experiment 11: derivation and test of the constant 57 m/s in the first loop boundary.

A preliminary calculation (θ0 = 0) gave the first loop boundary as
v_b ≈ √3 v_t + c / (L/D) with c ≈ 57 m/s. Here c is derived analytically and
tested numerically.

Derivation
----------
Dimensionless variables: z = v / v_t, τ = g t / v_t, ε = 1 / (L/D).

    dz/dτ = -sin θ - ε z²,        dθ/dτ = z - cos θ / z.

The drag-free invariant C = z cos θ - z³/3 changes with drag as

    dC/dτ = ε z² (z² - cos θ).                                        (1)

In the Cartesian form C = w_x - |w|³/3 (w = v / v_t) is continuous, and near
w = 0 we have C ≈ w_x: C is the signed miss distance that shows on which side of
zero the path passes. The loop boundary is the path that goes exactly through
w = 0, so C = 0 when it arrives there.

Starting at θ0 = 0 with z0 = √3 + δ gives C(0) = z0 - z0³/3 ≈ -2 δ.
The right-hand side of (1) is already proportional to ε, so to first order the
integral can be taken along the drag-free boundary path C = 0. There
cos θ = z²/3, sin θ = √(1 - z⁴/9), dτ = -dz / sin θ and the integrand is (2/3) z⁴:

    I = (2/3) ∫_0^√3 z⁴ / √(1 - z⁴/9) dz = 6√3 ∫_0^1 u⁴ / √(1 - u⁴) du.

Since d/du [u √(1 - u⁴)] = (1 - 3u⁴) / √(1 - u⁴), the integral ∫ u⁴/√(1-u⁴) du
is one third of ∫ du/√(1-u⁴) = ϖ/2 (ϖ = 2.62206, lemniscate constant):

    I = √3 ϖ.

The boundary condition is -2 δ + ε I = 0, so δ = (√3/2) ϖ ε.

nth boundary: without drag the path C = 0 is closed (vertical climb, stop,
vertical fall, pull-out). Each time it passes zero the path makes one more full
turn, and each full turn adds ε · 2I to C. At the nth boundary
-2 δ + (2n - 1) ε I = 0. Result:

    v_b,n ≈ √3 v_t [1 + (2n - 1) ϖ / (2 L/D)],   c = (√3/2) ϖ v_t.

For the ASK 21 (v_t = 25 m/s) c = 56.769 m/s.

Test
----
1. Find I by solving the ε = 0 path numerically and summing (1) along it.
2. Compute the true boundaries (crossings of θ = 0 by the spiral solved
   backwards from zero, Experiment 9) for many L/D; (L/D)(v_b,n - √3 v_t)/(2n - 1)
   must tend to c as L/D → ∞.
3. The error of the formula must shrink like (L/D)^-2. If c were wrong, the
   error would shrink like (L/D)^-1.
"""

import math
import sys
import time

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.special import gamma

from common import G, INK, INK_2, V_T, plt, save, setup_style

LDS = [20, 25, 34, 50, 75, 100, 150, 200, 300, 500, 1000, 2000, 5000, 10000]
N_MAX = 3
TOL = 1e-13
LD_ASK21 = 34.0
COLORS = ["#b3151b", "#2b2b2b", "#e08a1e"]
MARKERS = ["o", "s", "^"]

VARPI = gamma(0.25) ** 2 / (2.0 * math.sqrt(2.0 * math.pi))  # lemniscate constant
C_ANALYTIC = math.sqrt(3.0) / 2.0 * VARPI * V_T
V_FREE = math.sqrt(3.0) * V_T


def integral_along_frictionless_loop():
    """∫ z² (z² - cos θ) dτ along the ε = 0 boundary path, from (√3, θ = 0) to zero."""
    def rhs(tau, s):
        x, y, _ = s
        z = math.hypot(x, y)
        return [-z * y, -1.0 + z * x, z**4 - z * x]

    def top(tau, s):
        return s[1]

    top.terminal = True
    top.direction = -1
    sol = solve_ivp(rhs, (0.0, 50.0), [math.sqrt(3.0), 0.0, 0.0], method="DOP853",
                    rtol=TOL, atol=TOL, events=top)
    x_end, y_end, integral = sol.y_events[0][0]
    return integral, sol.t_events[0][0], math.hypot(x_end, y_end)


def boundaries(ld, n_max=N_MAX):
    """First n_max loop boundaries at θ0 = 0 (m/s): points where the path solved
    backwards from zero crosses the axis v_y = 0 on the side v_x > 0."""
    k = G / V_T**2

    def rhs(t, w):
        vx, vy = w
        kv = k * math.hypot(vx, vy)
        return [-kv * (vx / ld + vy), -G - kv * (vy / ld - vx)]

    def axis(t, w):
        return w[1]

    axis.terminal = 2 * n_max + 2
    sol = solve_ivp(rhs, (0.0, -5000.0), [0.0, 0.0], method="DOP853", rtol=TOL, atol=TOL,
                    events=axis)
    vx = sol.y_events[0][:, 0]
    out = vx[vx > 0.5][:n_max]
    if len(out) < n_max:
        raise RuntimeError(f"L/D = {ld}: only {len(out)} boundaries found")
    return out


def main():
    setup_style()
    t0 = time.time()
    print("=" * 72)
    print("Experiment 11: derivation of the constant in the first loop boundary")
    print(f"  lemniscate constant ϖ = {VARPI:.12f}")
    print(f"  analytic c = (√3/2) ϖ v_t = {C_ANALYTIC:.6f} m/s   (v_t = {V_T} m/s)")

    j4 = quad(lambda u: u**4 / math.sqrt(1.0 - u**4), 0.0, 1.0, epsabs=1e-14)[0]
    integral, tau_end, miss = integral_along_frictionless_loop()
    print("\n1) The integral I")
    print(f"  closed form √3 ϖ                     = {math.sqrt(3.0) * VARPI:.12f}")
    print(f"  6√3 ∫ u⁴/√(1-u⁴) du (quad)           = {6.0 * math.sqrt(3.0) * j4:.12f}")
    print(f"  sum of (1) along the ε = 0 path      = {integral:.12f}")
    print(f"     (the path reaches zero at τ = {tau_end:.6f}; |w| on arrival = {miss:.1e})")

    print("\n2) True boundaries and (L/D)(v_b,n - √3 v_t)/(2n - 1)")
    print("   L/D     v_b,1        v_b,2        v_b,3          n=1        n=2        n=3")
    table = {}
    for ld in LDS:
        vb = boundaries(ld)
        table[ld] = vb
        q = [ld * (vb[i] - V_FREE) / (2 * i + 1) for i in range(N_MAX)]
        print(f"  {ld:5d}  {vb[0]:11.7f}  {vb[1]:11.7f}  {vb[2]:11.7f}   "
              + "  ".join(f"{x:9.4f}" for x in q))

    print("\n   Extrapolation to L/D → ∞: q = c + d ε + e ε² (least squares for L/D ≥ 200)")
    fit_lds = np.array([ld for ld in LDS if ld >= 200], dtype=float)
    second = []
    for i in range(N_MAX):
        eps = 1.0 / fit_lds
        q = np.array([fit_ld * (table[fit_ld][i] - V_FREE) / (2 * i + 1) for fit_ld in fit_lds])
        e2, d, c = np.polyfit(eps, q, 2)
        second.append(d * (2 * i + 1))
        print(f"   n = {i + 1}: c = {c:.5f} m/s (difference from the analytic value {c - C_ANALYTIC:+.1e}),"
              f"  (2n-1) d = {d * (2 * i + 1):.2f} m/s")

    print("\n3) Error of the formula |v_b,n - √3 v_t - (2n-1) c/(L/D)| and its slope")
    errs = np.array([[abs(table[ld][i] - V_FREE - (2 * i + 1) * C_ANALYTIC / ld) for i in range(N_MAX)]
                     for ld in LDS])
    big = np.array(LDS) >= 100
    for i in range(N_MAX):
        slope = np.polyfit(np.log(np.array(LDS)[big]), np.log(errs[big, i]), 1)[0]
        print(f"   n = {i + 1}: log-log slope for L/D ≥ 100 {slope:.3f} (expected -2)")

    vb34 = table[34]
    print("\n4) ASK 21 (L/D = 34)")
    for i in range(N_MAX):
        lin = V_FREE + (2 * i + 1) * C_ANALYTIC / LD_ASK21
        quad2 = lin + second[i] / LD_ASK21**2
        print(f"   n = {i + 1}: true {vb34[i]:.4f}   first order {lin:.4f} (difference {vb34[i] - lin:+.4f})"
              f"   + second order (numerical d) {quad2:.4f} (difference {vb34[i] - quad2:+.4f})")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    lds = np.array(LDS, dtype=float)
    for i in range(N_MAX):
        q = np.array([ld * (table[ld][i] - V_FREE) / (2 * i + 1) for ld in LDS])
        ax.plot(1.0 / lds, q, color=COLORS[i], marker=MARKERS[i], label=f"n = {i + 1}")
        bx.loglog(lds, errs[:, i], color=COLORS[i], marker=MARKERS[i], label=f"n = {i + 1}")
    ax.axhline(C_ANALYTIC, color=INK, linestyle="--", linewidth=1.2)
    ax.set_ylim(52.0, 96.0)
    ax.text(0.049, C_ANALYTIC - 0.8,f"analytic $c_1$ = {C_ANALYTIC:.2f} m/s",
            color=INK, fontsize=9, ha="right", va="top")
    ax.axvline(1.0 / LD_ASK21, color=INK_2, linewidth=0.8, linestyle=":")
    ax.text(1.0 / LD_ASK21, ax.get_ylim()[1], " ASK 21", color=INK_2, fontsize=8, va="top", ha="left")
    ax.set_xlim(-0.001, 0.051)
    ax.set_xlabel("1 / (L/D)")
    ax.set_ylabel("$(L/D)(v_{b,n} - \\sqrt{3}\\,v_t)\\,/\\,(2n-1)$   (m/s)")
    ax.set_title("The effect of drag tends to $c_1$ as L/D → ∞")
    ax.legend(loc="upper left", fontsize=9)

    ref_ld = np.array([100.0, 10000.0])
    ref = errs[LDS.index(100), 0] * (ref_ld / 100.0) ** -2
    bx.loglog(ref_ld, ref * 0.4, color=INK_2, linestyle="--", linewidth=1.0, label="slope −2")
    bx.axvline(LD_ASK21, color=INK_2, linewidth=0.8, linestyle=":")
    bx.text(LD_ASK21 * 1.08, 2e-7, "ASK 21", color=INK_2, fontsize=8, va="bottom", ha="left")
    bx.set_xlabel("L/D")
    bx.set_ylabel("|true boundary − formula|   (m/s)")
    bx.set_title("The error of the formula shrinks like (L/D)⁻²")
    bx.legend(loc="upper right", fontsize=9)
    save(fig, "exp11_c_derivation.png")
    print(f"\ntime {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
