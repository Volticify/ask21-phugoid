"""Experiment 11c: a one-line law for all loop boundaries at high speed.

Dimensionless model (z = v/v_t, eps = 1/(L/D)), polar form:
    d ln z / d theta = -(eps + sin(theta)/z^2) / (1 - cos(theta)/z^2)
At high speed this is expanded in 1/z^2 and integrated over one full turn (theta: 0 -> 2 pi):
    Delta ln z = -2 pi eps (1 - 2/z^2) + O(eps/z^4, eps^2).
The gravity term sin(theta)/z^2 integrates to zero for constant z, but drag reduces z in the second
half of the turn (1/z^2 = (1 + 2 eps theta)/z0^2), so the integral is -4 pi eps/z^2.
A glider that starts at theta0 = 0 with speed b_{n+1} returns to theta = 0 after one turn with speed b_n:
    ln(b_{n+1}/b_n) = 2 pi eps (1 - 2 v_t^2/b^2)   =>   d(b^2)/dn = 4 pi eps (b^2 - 2 v_t^2)
    =>  b_n^2 - 2 v_t^2 = (b_m^2 - 2 v_t^2) exp(4 pi (n - m)/(L/D)).
Physical meaning: at high speed each loop is a circle of radius v_t^2/g. The mean of v^2 along the circle
is v_bot^2 - 2 v_t^2 (the square of the speed at the height of the centre). In each turn drag takes
2 pi eps times this mean from the kinetic energy, so v_bot^2 - 2 v_t^2 shrinks by the same factor
exp(-4 pi/(L/D)) in each turn.

Test (exact boundaries from the backward integration of Experiment 11b, boundaries_()):
  1) For six L/D the local exponent ln q_n/(4 pi eps), q_n = (z_{n+1}^2 - 2)/(z_n^2 - 2); -> 1 if the law holds.
  2) Ratios: does ln(b_{n+1}/b_n)/(2 pi eps) fall on one curve, 1 - 2/z^2, for all L/D?
  3) L/D = 34: closed-form formula of Experiment 11b for n = 1, 2 and this law for n >= 3 (from b_2 of 11b);
     error of each boundary (m/s).
  4) One line for the number of loops: N(v0) = 2 + floor[(L/D)/(4 pi) ln((v0^2 - 2 v_t^2)/(b_2^2 - 2 v_t^2))],
     b_2 here is the estimate of 11b (b2_est); the scan starts just above the numerical b_2.
Output: figures/exp11c_boundary_law.png, figures/exp11c_output.txt and a table on the screen.
Run: python experiments/exp11c_boundary_law.py
"""
from math import exp, log, pi, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exp11b_second_order import VT, a, b, boundaries_

ROOT_DIR = Path(__file__).resolve().parent.parent
LD_LIST = [(15, 12), (25, 14), (34, 16), (50, 20), (100, 36), (200, 64)]
ROWS = []


def write_line(s=""):
    print(s)
    ROWS.append(s)


def closed_11b(n, ld):
    eps = 1.0 / ld
    return sqrt(3) + eps * a(n) + eps ** 2 * b(n)


def law(z_m, m, n, ld):
    """From b_m to the nth boundary: z_n^2 - 2 = (z_m^2 - 2) exp(4 pi (n - m)/(L/D))."""
    return np.sqrt(2.0 + (z_m ** 2 - 2.0) * np.exp(4 * pi * (np.asarray(n) - m) / ld))


def main():
    write_line("Experiment 11c: boundary law at high speed  b_n^2 - 2 v_t^2 ∝ exp(4πn/(L/D))")
    write_line("Exact boundaries: backward integration of Experiment 11b (DOP853, rtol 1e-13).")
    write_line("")
    write_line("1) Local exponent ln q_n/(4πε), q_n = (z_{n+1}² − 2)/(z_n² − 2); 1 if the law holds")
    write_line(" L/D   e^(4π/(L/D))   n=1     n=2     n=3    last three n       speed from which it stays within 1%")
    data_ = {}
    for ld, nmax in LD_LIST:
        eps = 1.0 / ld
        z = boundaries_(eps, nmax)
        u = z ** 2 - 2.0
        us = np.log(u[1:] / u[:-1]) / (4 * pi * eps)
        within = np.abs(us - 1) < 0.01
        k = len(us)
        while k > 0 and within[k - 1]:
            k -= 1
        data_[ld] = (z, us)
        write_line(f" {ld:4d}   {exp(4 * pi * eps):9.5f}    {us[0]:.4f}  {us[1]:.4f}  {us[2]:.4f}   "
            + " ".join(f"{x:.5f}" for x in us[-3:])
            + f"   n ≥ {k + 1}: v ≥ {VT * z[k]:.1f} m/s (z ≥ {z[k]:.2f})")
    write_line("")

    write_line("2) Ratio of successive boundaries: ln(b_{n+1}/b_n)/(2πε) and theory 1 − 2/z² (z = root mean square of the two boundaries)")
    for ld in (34, 100):
        z, _ = data_[ld]
        zz = np.sqrt((z[1:] ** 2 + z[:-1] ** 2) / 2)
        measured = np.log(z[1:] / z[:-1]) * ld / (2 * pi)
        theory = 1 - 2 / zz ** 2
        sec = [0, 1, 2, 4, 8, len(zz) - 1]
        write_line(f"  L/D = {ld}: " + "; ".join(f"z={zz[i]:.2f}: {measured[i]:.4f} / {theory[i]:.4f}" for i in sec))
    z34 = data_[34][0]
    ratio = z34[1:] / z34[:-1]
    write_line(f"  The ratio itself at L/D = 34: {ratio[0]:.4f}, {ratio[1]:.4f}, {ratio[2]:.4f} ... {ratio[-1]:.4f}; limit e^(2π/34) = {exp(2 * pi / 34):.4f}")
    write_line("")

    write_line("3) L/D = 34, boundaries (m/s): exact / 11b closed form / law (from b_1 of 11b) / law (from b_2 of 11b)")
    ld = 34
    n = np.arange(1, len(z34) + 1)
    k11b = np.array([closed_11b(k, ld) for k in n])
    y1 = law(closed_11b(1, ld), 1, n, ld)
    y2 = law(closed_11b(2, ld), 2, n, ld)
    for k in n:
        i = k - 1
        write_line(f"  n = {k:2d}: {VT * z34[i]:8.3f}   11b {VT * k11b[i]:8.3f} ({VT * (k11b[i] - z34[i]):+7.3f})"
            f"   law/b1 {VT * y1[i]:8.3f} ({VT * (y1[i] - z34[i]):+6.3f})"
            f"   law/b2 {VT * y2[i]:8.3f} ({VT * (y2[i] - z34[i]):+6.3f}, {100 * (y2[i] / z34[i] - 1):+.2f}%)")
    combined = np.where(n <= 2, k11b, y2)
    error = np.abs(VT * (combined - z34))
    write_line(f"  Combined recipe (n ≤ 2: 11b, n ≥ 3: law): largest error {error.max():.3f} m/s, "
        f"largest relative error {100 * np.max(np.abs(combined / z34 - 1)):.2f}% (n = 1–{len(n)}, up to {VT * z34[-1]:.0f} m/s)")
    write_line("")

    write_line("4) One line for the number of loops: N(v0) = 2 + floor[(L/D)/(4π) · ln((v0² − 2v_t²)/(b_2² − 2v_t²))], b_2: 11b")
    b2_est, b2_num = closed_11b(2, ld), z34[1]
    v0 = np.arange(int(np.ceil(100 * VT * b2_num)), 20001) / 100  # no start lies exactly on a boundary
    zv = v0 / VT
    estimate = 2 + np.floor(ld / (4 * pi) * np.log((zv ** 2 - 2) / (b2_est ** 2 - 2)))
    true_count = np.searchsorted(z34, zv)
    correct = estimate == true_count
    far_ = np.min(np.abs(zv[:, None] - z34[None, :]), axis=1) * VT
    write_line(f"  v0 = {v0[0]:.2f}–200 m/s, step 0.01 m/s: {correct.sum()} of {len(v0)} counts are correct ({100 * correct.mean():.2f}%)")
    if (~correct).any():
        write_line(f"  the {(~correct).sum()} wrong counts are at most {far_[~correct].max():.3f} m/s away from a boundary")
    write_line("")

    # ---- figure
    colour = {15: "#2b2b2b", 25: "#e08a1e", 34: "#b3151b", 50: "#3d7a4b", 100: "#c98bb0", 200: "#7f7f7f"}
    fig, (s1, s2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    zk = np.geomspace(1.75, 130, 400)
    s1.plot(zk, 1 - 2 / zk ** 2, color="0.2", lw=1.4, ls="--", label="theory: $1 - 2v_t^2/v^2$", zorder=1)
    for L, _ in reversed(LD_LIST):  # keep the dense L/D = 200 points at the bottom
        z, _ = data_[L]
        zz = np.sqrt((z[1:] ** 2 + z[:-1] ** 2) / 2)
        measured = np.log(z[1:] / z[:-1]) * L / (2 * pi)
        s1.plot(zz, measured, "o", ms=3.6, color=colour[L], label=f"L/D = {L}", zorder=2)
    handles_, name_ = s1.get_legend_handles_labels()
    order_ = [0] + list(range(len(handles_) - 1, 0, -1))
    s1.set_xscale("log")
    s1.set_xticks([2, 3, 5, 10, 20, 50, 100])
    s1.set_xticklabels(["2", "3", "5", "10", "20", "50", "100"])
    s1.set_xlabel("boundary speed $v/v_t$")
    s1.set_ylabel(r"$\ln(v_{b,n+1}/v_{b,n})\;/\;(2\pi/(L/D))$")
    s1.set_title("Six L/D values, one curve: ratios grow as $1 - 2v_t^2/v^2$", fontsize=11, loc="left")
    s1.legend([handles_[i] for i in order_], [name_[i] for i in order_], frameon=False, fontsize=8.5, ncol=2, loc="lower right")
    s1.grid(alpha=0.25, which="both")

    s2.semilogy(n, VT * np.abs(np.array([sqrt(3) + a(k) / 34 for k in n]) - z34), "s-", color="#9a9a9a", ms=4,
                lw=1.3, label="Experiment 11: first order")
    s2.semilogy(n, VT * np.abs(k11b - z34), "o-", color="#2b2b2b", ms=4, lw=1.5, label="Experiment 11b: second order")
    s2.semilogy(n[2:], VT * np.abs(y2[2:] - z34[2:]), "D-", color="#b3151b", ms=4, lw=1.5,
                label="exponential law")
    s2.set_xlabel("boundary number n (L/D = 34)")
    s2.set_ylabel("|estimate − true boundary| (m/s)")
    s2.set_title("11b for small n, the law for large n", fontsize=11, loc="left")
    s2.set_xticks(n[::2])
    s2.legend(frameon=False, fontsize=9, loc="upper left")
    s2.grid(alpha=0.25, which="both")
    out = ROOT_DIR / "figures" / "exp11c_boundary_law.png"
    fig.savefig(out, dpi=170)
    write_line(f"figure: {out.relative_to(ROOT_DIR)}")
    (ROOT_DIR / "figures" / "exp11c_output.txt").write_text("\n".join(ROWS) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
