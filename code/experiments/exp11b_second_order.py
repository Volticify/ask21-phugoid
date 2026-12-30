"""Experiment 11b: second-order term of the loop boundaries, for all n.

Dimensionless Barba model (z = v/v_t, tau = g t/v_t, eps = 1/(L/D)), Cartesian form:
    dw/dtau = (0, -1) + |w| (-w_y - eps w_x,  w_x - eps w_y)
The trajectory that runs backwards from the zero-speed point gives the nth loop
boundary (theta0 = 0) at its nth crossing of the positive w_x axis.

Derivation (paper, Section 4.11):
  * With theta as parameter, dC/dtheta = eps z^3 exactly (C = z cos(theta) - z^3/3).
  * The backward trajectory to the nth boundary has (2n-1) quarter arcs; between the
    arcs it passes near the zero-speed point, and these passages do not contribute at
    order eps^2.
  * On the outer branch z^3 = z0^3 - (9/2) C + ...,  z0 = sqrt(3 cos theta).
  =>  z_b,n = sqrt(3) + eps (2n-1) I/2 + eps^2 b_n + ...,  I = sqrt(3)*varpi
      b_n = (9/4) [pi I n (n-1) + 3 sqrt(3) K] - (sqrt(3)/8) (2n-1)^2 I^2,
      K = int_0^{pi/2} theta cos^{3/2}(theta) dtheta.
      (b_n is written as β_n in the figure.)
  * The next term is eps^3 for all n. The inner layer gives no extra term in the
    passages: near the zero-speed point (sin theta ~ 1) z^3 dtheta = (C z - (2/3) z^4) dz
    is an exact polynomial. (My first guess for n >= 2 was eps^(8/3); the numerical
    slope of 1.0 ruled it out.)

Output: figures/exp11b_second_order.png and a table on the screen.
Run: python experiments/exp11b_second_order.py
"""
from math import gamma, pi, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad, solve_ivp

ROOT_DIR = Path(__file__).resolve().parent.parent
VARPI = gamma(0.25) ** 2 / (2 * sqrt(2 * pi))
I = sqrt(3) * VARPI
K = quad(lambda t: t * np.cos(t) ** 1.5, 0, pi / 2, epsabs=1e-14, epsrel=1e-13, limit=200)[0]
VT = 25.0
NMAX = 4
COUNTER = {"nfev": 0}  # f calls of the last backward run


def a(n):
    return (2 * n - 1) * I / 2


def b(n):
    return 2.25 * (pi * I * n * (n - 1) + 3 * sqrt(3) * K) - sqrt(3) / 8 * (2 * n - 1) ** 2 * I ** 2


def boundaries_(eps, nmax=NMAX):
    """First nmax crossings of the positive w_x axis by the backward trajectory (z values)."""

    def backward(s, w):
        x, y = w
        r = np.hypot(x, y)
        return [r * (y + eps * x), 1.0 - r * (x - eps * y)]

    def section(s, w):
        return w[1]

    section.direction = -1
    section.terminal = int(nmax)  # stop exactly at the last boundary asked for
    sol = solve_ivp(backward, (0.0, 4.6 * nmax + 6.0), [0.0, 0.0], method="DOP853",
                    rtol=1e-13, atol=1e-15, events=section)
    if not sol.success or sol.status != 1 or len(sol.y_events[0]) != nmax:
        raise RuntimeError(f"eps={eps}: {len(sol.y_events[0])} of {nmax} boundaries found ({sol.message})")
    zs = sol.y_events[0][:, 0]
    if not np.all(zs > 0.0):
        raise RuntimeError(f"eps={eps}: a crossing lies on the negative w_x axis")
    COUNTER["nfev"] = sol.nfev
    return zs


def main():
    LD = np.array([34, 50, 70, 100, 140, 200, 280, 400, 560, 800, 1130, 1600, 2260, 3200, 4500])
    eps = 1.0 / LD
    Z = np.array([boundaries_(e) for e in eps])
    n = np.arange(1, NMAX + 1)
    bn = np.array([b(k) for k in n])
    r = (Z - sqrt(3) - eps[:, None] * np.array([a(k) for k in n])) / eps[:, None] ** 2
    diff_ = r - bn

    print(f"varpi = {VARPI:.12f}, I = {I:.12f}, K = {K:.15f}")
    print("b_n (in units of z):", np.round(bn, 6), "  d_n = v_t b_n (m/s):", np.round(VT * bn, 3))
    print("\nAt L/D = 34 (m/s):")
    for k in n:
        z1 = sqrt(3) + a(k) / 34
        z2 = z1 + b(k) / 34 ** 2
        print(f"  n = {k}: true {VT * Z[0, k - 1]:.4f}   1st order {VT * z1:.4f} (error {VT * (z1 - Z[0, k - 1]):+.4f})"
              f"   2nd order {VT * z2:.4f} (error {VT * (z2 - Z[0, k - 1]):+.4f})")
    print("\n r_n = (z_b - sqrt3 - eps a_n)/eps^2  ->  b_n")
    print("   L/D " + "".join(f"      r_{k}   " for k in n))
    for i, ld in enumerate(LD):
        print(f"  {ld:5d} " + "".join(f"{r[i, k - 1]:12.6f}" for k in n))
    print("  b_n   " + "".join(f"{x:12.6f}" for x in bn))
    print("\n Slope of the remainder (r_n - b_n), smallest 6 eps (log-log):")
    slope_ = []
    for k in n:
        m = np.polyfit(np.log(eps[-6:]), np.log(np.abs(diff_[-6:, k - 1])), 1)[0]
        slope_.append(m)
        print(f"  n = {k}: slope {m:.3f}   (expected: 1, i.e. error of order eps^3)")

    # ---- figure
    colour = ["#b3151b", "#2b2b2b", "#e08a1e", "#3d7a4b"]
    fig, (s1, s2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for k in n:
        c = colour[k - 1]
        s1.plot(eps, r[:, k - 1] / bn[k - 1], "o-", color=c, ms=4, lw=1.5, label=f"n = {k}")
        s2.loglog(eps, np.abs(diff_[:, k - 1]), "o-", color=c, ms=4, lw=1.5, label=f"n = {k}")
    s1.axhline(1.0, color="0.35", lw=1, ls="--")
    s1.set_xscale("log")
    s1.set_xlabel("ε = 1/(L/D)")
    s1.set_ylabel("measured ε² coefficient / formula $\\beta_n$")
    s1.set_title("The second-order coefficient tends to the formula", fontsize=11, loc="left")
    s1.legend(frameon=False, fontsize=9)
    s1.grid(alpha=0.25, which="both")
    e_ref = np.array([eps[-1], eps[4]])
    s2.loglog(e_ref, 0.6 * np.abs(diff_[-1, 0]) * (e_ref / e_ref[0]), color="0.35", lw=1, ls="--")
    s2.text(e_ref[1] * 1.08, 0.6 * np.abs(diff_[-1, 0]) * (e_ref[1] / e_ref[0]), "slope 1", fontsize=9, color="0.3", va="center")
    s2.set_xlabel("ε = 1/(L/D)")
    s2.set_ylabel("|measured coefficient − $\\beta_n$|")
    s2.set_title("The remainder shrinks with ε: error of order ε³", fontsize=11, loc="left")
    s2.legend(frameon=False, fontsize=9, loc="lower right")
    s2.grid(alpha=0.25, which="both")
    out = ROOT_DIR / "figures" / "exp11b_second_order.png"
    fig.savefig(out, dpi=170)
    print("\nfigure:", out.relative_to(ROOT_DIR))
    np.savez(ROOT_DIR / "figures" / "exp11b_data.npz", LD=LD, Z=Z, r=r, bn=bn, slope_=np.array(slope_))


if __name__ == "__main__":
    main()
