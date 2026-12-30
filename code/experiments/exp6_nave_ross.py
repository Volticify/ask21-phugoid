"""Experiment 6: work based on the passive descent model of Nave & Ross (2019).

Source (peer reviewed): G. K. Nave Jr., S. D. Ross, "Global phase space structures in a
model of passive descent", Communications in Nonlinear Science and Numerical
Simulation 77 (2019) 54-80, doi:10.1016/j.cnsns.2019.04.018 (arXiv:1804.05099).

Dimensionless model of the article (Eqs. 3 and 4), gamma clockwise, positive downwards:
    polar:     v' = -C_D(a) v^2 + sin(g),   g' = -C_L(a) v + cos(g)/v,   a = theta + g
    Cartesian: vx' = v^2 (C_L sin g - C_D cos g),  vz' = v^2 (C_L cos g + C_D sin g) - 1
Eigenvalues of the linearisation (Eqs. 48-50):
    lambda = C_D / (2 (C_L^2 + C_D^2)^(1/4)) * (-tau +- sqrt(tau^2 - 8 Delta)),
    tau = C_L'/C_D + 3,  Delta = (C_L/C_D)' + (C_L/C_D)^2 + 1.
Flat plate (Eq. 9): C_D = 1.4 - cos(2a), C_L = 1.2 sin(2a).

Not in the article, added here:
  6A  The case of constant coefficients (C_L, C_D constant = phugoid/Zhukovskii model) is
      not studied in the article. Eq. 50 then reduces to a closed form; it is checked
      whether it gives the damping rate of Experiment 4b and the Lanchester period for
      the ASK 21.
  6B  Flat plate, theta = -5 degrees: the equilibrium and its type of stability (article:
      stable node) are computed again; trajectories are drawn, including release from
      rest (v = 0).
  6C  The article uses only LSODA and does not state the tolerance. The methods of the
      course are compared in polar and Cartesian form at a low initial speed.
"""

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from common import G, INK, INK_2, STYLE, V_T, plt, save, setup_style
from methods import FIXED_STEP_METHODS, rkf45
from model import ASK21, SingularSpeedError, f

THETA_PLATE = math.radians(-5.0)


# ---------------------------------------------------------------- coefficients
def flat_plate(a):
    """Flat plate (Nave & Ross Eq. 9): C_L, C_D and their derivatives."""
    return 1.2 * math.sin(2 * a), 1.4 - math.cos(2 * a), 2.4 * math.cos(2 * a), 2.0 * math.sin(2 * a)


def constant(cl, cd):
    """Constant coefficients: the phugoid model. The derivatives are zero."""
    return lambda a: (cl, cd, 0.0, 0.0)


# ---------------------------------------------------------------- equations
def rhs_polar(coef, theta):
    def rhs(t, u):
        v, g = u
        if v <= 0.0:
            raise SingularSpeedError(f"v = {v:.3e}: the polar form is undefined")
        cl, cd, _, _ = coef(theta + g)
        return np.array([-cd * v * v + math.sin(g), -cl * v + math.cos(g) / v])

    return rhs


def rhs_cartesian(coef, theta):
    def rhs(t, w):
        vx, vz = w
        v2 = vx * vx + vz * vz
        g = -math.atan2(vz, vx)  # article: g = -arctan(vz/vx); atan2 is valid in every quadrant
        cl, cd, _, _ = coef(theta + g)
        return np.array([v2 * (cl * math.sin(g) - cd * math.cos(g)),
                         v2 * (cl * math.cos(g) + cd * math.sin(g)) - 1.0])

    return rhs


def to_cartesian(u):
    v, g = u[..., 0], u[..., 1]
    return np.stack([v * np.cos(g), -v * np.sin(g)], axis=-1)


# ---------------------------------------------------------------- equilibrium
def equilibria(coef, theta, n=4000):
    """Finds the roots of cot g = (C_L/C_D)(g + theta) in the interval (0, pi) (Eq. 13)."""
    def h(g):
        cl, cd, _, _ = coef(theta + g)
        return math.cos(g) / math.sin(g) - cl / cd

    grid = np.linspace(1e-6, math.pi - 1e-6, n)
    vals = [h(g) for g in grid]
    roots = [brentq(h, grid[i], grid[i + 1], xtol=1e-14)
             for i in range(n - 1) if vals[i] * vals[i + 1] < 0]
    out = []
    for g in roots:
        cl, cd, _, _ = coef(theta + g)
        out.append((g, (cl * cl + cd * cd) ** -0.25))
    return out


def eigen_paper(coef, theta, g):
    """Nave & Ross Eqs. 48-50."""
    cl, cd, dcl, dcd = coef(theta + g)
    tau = dcl / cd + 3.0
    delta = (dcl * cd - cl * dcd) / cd**2 + (cl / cd) ** 2 + 1.0
    s = np.sqrt(complex(tau * tau - 8.0 * delta))
    k = cd / (2.0 * (cl * cl + cd * cd) ** 0.25)
    return np.array([k * (-tau + s), k * (-tau - s)])


def jacobian_fd(rhs, u, eps=1e-7):
    f0 = rhs(0.0, u)
    J = np.empty((len(u), len(u)))
    for j in range(len(u)):
        du = np.zeros(len(u))
        du[j] = eps * max(1.0, abs(u[j]))
        J[:, j] = (rhs(0.0, u + du) - rhs(0.0, u - du)) / (2 * du[j])
    return J


# ---------------------------------------------------------------- 6A
def part_a():
    print("\n6A: Nave & Ross Eq. 50 for constant coefficients (phugoid)")
    ld = ASK21.ld_ratio
    coef = constant(1.0, 1.0 / ld)  # scaling: v = v_t v~, t = (v_t/g) t~
    (g_eq, v_eq), = equilibria(coef, 0.0)
    lam_paper = eigen_paper(coef, 0.0, g_eq)
    lam_fd = np.linalg.eigvals(jacobian_fd(rhs_polar(coef, 0.0), np.array([v_eq, g_eq])))
    scale = G / V_T
    sigma_paper = -lam_paper[0].real * scale
    omega_paper = abs(lam_paper[0].imag) * scale

    # Independent check: (v, theta) Jacobian of the dimensional f of this project.
    theta_dim = -g_eq
    u_dim = np.array([v_eq * V_T, theta_dim, 0.0, 0.0])
    J_dim = jacobian_fd(lambda t, s: f(t, np.r_[s, 0.0, 0.0])[:2], u_dim[:2])
    lam_dim = np.linalg.eigvals(J_dim)

    closed_sigma = 1.5 * G / (V_T * ld) * (1 + 1 / ld**2) ** -0.25
    closed_omega = G / V_T * math.sqrt(8 * (1 + ld * ld) - 9) / (2 * ld * (1 + 1 / ld**2) ** 0.25)
    print(f"  equilibrium: gamma* = {math.degrees(g_eq):.4f} degrees (downwards), v*/v_t = {v_eq:.6f}")
    print(f"  Eq. 50 (dimensionless): lambda = {lam_paper[0]:.6f}")
    print(f"  finite-difference Jacobian (dimensionless): lambda = {lam_fd[np.argmax(lam_fd.imag)]:.6f}")
    print(f"  Jacobian of the dimensional f: lambda = {lam_dim[np.argmax(lam_dim.imag)]:.6f} 1/s")
    print(f"  sigma: Eq. 50 -> {sigma_paper:.6f} 1/s, closed form -> {closed_sigma:.6f} 1/s,"
          f" approximate (3/2) g/(v_t L/D) -> {1.5 * G / (V_T * ld):.6f} 1/s")
    print(f"  damped period: 2 pi/omega = {2 * math.pi / omega_paper:.4f} s"
          f" (closed form {2 * math.pi / closed_omega:.4f} s),"
          f" Lanchester pi sqrt2 v_t/g = {math.pi * math.sqrt(2) * V_T / G:.4f} s")
    disc = 9 - 8 * (1 + ld * ld)
    print(f"  tau^2 - 8 Delta = {disc:.1f} < 0 -> stable focus (damped oscillation = phugoid)")
    return {"sigma": sigma_paper, "T": 2 * math.pi / omega_paper}


# ---------------------------------------------------------------- 6B
def part_b():
    print("\n6B: flat plate, theta = -5 degrees")
    coef = flat_plate
    eqs = equilibria(coef, THETA_PLATE)
    for g_eq, v_eq in eqs:
        lam_p = eigen_paper(coef, THETA_PLATE, g_eq)
        lam_f = np.linalg.eigvals(jacobian_fd(rhs_polar(coef, THETA_PLATE), np.array([v_eq, g_eq])))
        kind = ("stable node" if np.all(np.abs(lam_p.imag) < 1e-12) and np.all(lam_p.real < 0)
                else "stable focus" if np.all(lam_p.real < 0) else "unstable/saddle")
        print(f"  equilibrium: gamma* = {math.degrees(g_eq):.3f} degrees, v* = {v_eq:.5f};"
              f" lambda (Eq. 50) = {np.sort(lam_p.real)}; finite difference = {np.sort(lam_f.real)} -> {kind}")
    print(f"  number of equilibria: {len(eqs)} (article, Theorem 2: an odd number)")

    g_eq, v_eq = eqs[0]
    w_eq = to_cartesian(np.array([v_eq, g_eq]))
    rhs = rhs_cartesian(coef, THETA_PLATE)
    starts = [(0.0, 0.0)] + [(vx, vz) for vx in (-1.0, 0.0, 1.0, 2.0) for vz in (-2.0, 0.0, 1.0)
                             if (vx, vz) != (0.0, 0.0)]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for k, w0 in enumerate(starts):
        sol = solve_ivp(rhs, (0, 12), w0, method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.01)
        rest = k == 0
        ax.plot(sol.y[0], sol.y[1], color=INK if rest else "#9b9a96", lw=2.0 if rest else 1.0,
                zorder=3 if rest else 2, label="Release from rest (v = 0)" if rest else None)
        ax.plot(*w0, "o", ms=3.5, color=INK if rest else "#9b9a96")
    ax.plot(*w_eq, "*", ms=14, color="#b3151b", zorder=4, label="Equilibrium (stable node)")
    ax.set_xlabel("$v_x$ (dimensionless)")
    ax.set_ylabel("$v_z$ (dimensionless)")
    ax.set_title("Flat plate: trajectories settle along one curve")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.set_aspect("equal")
    save(fig, "exp6a_velocity_plane.png")
    print(f"  equilibrium velocity (Cartesian): vx = {w_eq[0]:.4f}, vz = {w_eq[1]:.4f}")


# ---------------------------------------------------------------- 6C
DTS = [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]
T_END = 3.0
V0 = 0.02  # low initial speed, horizontal launch: starts with gamma' = cos(g)/v = 50


def fit_order(dts, errs):
    pts = [(d, e) for d, e in zip(dts, errs) if np.isfinite(e) and 1e-11 < e < 1e-1]
    if len(pts) < 3:
        return float("nan")
    # Least squares over all valid points, so that error cancellation at one point does not spoil the slope.
    d, e = np.log(np.array(pts)).T
    return float(np.polyfit(d, e, 1)[0])


def part_c():
    print(f"\n6C: flat plate, slow horizontal launch v0 = {V0}, t = 0..{T_END}")
    coef = flat_plate
    rp, rc = rhs_polar(coef, THETA_PLATE), rhs_cartesian(coef, THETA_PLATE)
    u0p = np.array([V0, 0.0])
    u0c = to_cartesian(u0p)
    ref = solve_ivp(rc, (0, T_END), u0c, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
    ref_p = solve_ivp(rp, (0, T_END), u0p, method="DOP853", rtol=1e-13, atol=1e-14)
    print(f"  reference: Cartesian DOP853 at the end = {ref}; difference from polar DOP853 ="
          f" {np.max(np.abs(to_cartesian(ref_p.y[:, -1]) - ref)):.1e} ({ref_p.nfev} f calls)")

    results = {}
    for name, method in FIXED_STEP_METHODS.items():
        row = {}
        for form, rhs, u0 in (("polar", rp, u0p), ("Cartesian", rc, u0c)):
            errs, stats = [], []
            for dt in DTS:
                sol = method(rhs, (0.0, T_END), u0, dt)
                if sol.status != "ok":
                    errs.append(np.nan)
                else:
                    end = to_cartesian(sol.u[-1]) if form == "polar" else sol.u[-1]
                    errs.append(float(np.max(np.abs(end - ref))))
                stats.append(sol.status)
            row[form] = (errs, stats, fit_order(DTS, errs))
        results[name] = row

    print("  error at the end (max norm); 'singular' or 'diverged' = the method did not reach the end")
    print(f"  {'method':<15}{'form':<11}" + "".join(f"{d:>10}" for d in DTS) + "   slope")
    for name, row in results.items():
        for form, (errs, stats, p) in row.items():
            cells = "".join(f"{e:>10.1e}" if np.isfinite(e) else f"{s[:8]:>10}" for e, s in zip(errs, stats))
            print(f"  {name:<15}{form:<11}{cells}   {p:5.2f}")

    print("  RKF45 (tolerance -> f calls, error):")
    rkf = {}
    for form, rhs, u0 in (("polar", rp, u0p), ("Cartesian", rc, u0c)):
        rkf[form] = []
        for tol in (1e-4, 1e-6, 1e-8):
            sol = rkf45(rhs, (0.0, T_END), u0, tol, h0=1e-3)
            end = to_cartesian(sol.u[-1]) if form == "polar" else sol.u[-1]
            err = float(np.max(np.abs(end - ref))) if sol.status == "ok" else float("nan")
            hmin = float(np.min(np.diff(sol.t)))
            rkf[form].append((tol, sol.nfev, err, hmin))
            print(f"    {form:<10} tol={tol:.0e}: {sol.nfev:5d} f, error {err:.1e}, smallest h {hmin:.1e} ({sol.status})")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharex=True, sharey=True)
    for ax, form in zip(axes, ("polar", "Cartesian")):
        for name, row in results.items():
            errs = np.array(row[form][0])
            st = STYLE[name]
            ax.loglog(DTS, errs, marker=st["marker"], color=st["color"], ms=5, lw=1.4,
                      label=name)
        ax.set_title(f"{form.capitalize()} form")
        ax.set_xlabel("Δt (dimensionless)")
        ax.grid(True, which="major")
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Error at the final time")
    fig.suptitle(f"At low speed ($v_0$ = {V0}) the polar form gives a much larger error for the same Δt", color=INK)
    save(fig, "exp6b_polar_cartesian.png")
    return results, rkf


def main():
    setup_style()
    print("Experiment 6: based on the Nave & Ross (2019) model")
    part_a()
    part_b()
    part_c()


if __name__ == "__main__":
    main()
