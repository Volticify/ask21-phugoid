"""Experiment 12d: 1/Ω shift of the first loop boundary, from a quasi-steady model.

For large Ω the angle of attack deviates from equilibrium by a ≈ -(2ζ/Ω) γ'/|w| (γ' = dγ/dτ, the turning rate of
Barba). Adding this deviation to the Barba model gives the outer solution of the pitch model to first order (1/Ω).
The boundary is the trajectory that reaches z = 0 at θ = π/2; with θ as the independent variable it is found by
integrating backwards from θ = π/2 to 0:

    dz/dθ = ż / θ',   ż = -sin θ - f_D(α0 + a) z²,   θ' = -cos θ / z + f_L(α0 + a) z,
    a = -2 ζ μ (z² - cos θ) / z²,   μ = 1/Ω.

Shift coefficient A = v_t dz_b/dμ (central difference at μ = 0). Quasi-steady analytic result (ε = 0):
A = v_t (2ζ/√3) [f_L' - (√3/3) f_D' I],  I = √3 ϖ.  Numerical measurement (Experiment 12): A ≈ 143 m/s.
"""

import math
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp

from model_pitch import Aero

V_T = 25.0
ZETA = 0.5


def boundary_z(mu, eps_scale=1.0, aero=Aero(), zeta=ZETA):
    """First boundary z_b on the ray θ0 = 0 in the quasi-steady model (dimensionless)."""
    a0 = aero.alpha0
    fl0, fd0 = aero.ratios(a0)

    def rhs(th, y):
        z = y[0]
        c = math.cos(th)
        a = -2.0 * zeta * mu * (z * z - c) / (z * z)
        fl, fd = aero.ratios(a0 + a)
        fd = fd0 * eps_scale + (fd - fd0)
        zdot = -math.sin(th) - fd * z * z
        thdot = -c / z + fl * z
        return [zdot / thdot]

    th_s = math.pi / 2 - 1e-7
    z_s = math.sqrt(3.0 * math.cos(th_s))
    sol = solve_ivp(rhs, (th_s, 0.0), [z_s], method="DOP853", rtol=1e-13, atol=1e-15)
    return sol.y[0, -1]


def main():
    aero = Aero()
    a0 = aero.alpha0
    h = 1e-6
    flp = (aero.ratios(a0 + h)[0] - aero.ratios(a0 - h)[0]) / (2 * h)
    fdp = (aero.ratios(a0 + h)[1] - aero.ratios(a0 - h)[1]) / (2 * h)
    varpi = math.gamma(0.25) ** 2 / (2 * math.sqrt(2 * math.pi))
    big_i = math.sqrt(3) * varpi
    print(f"f_L'(α0) = {flp:.5f} 1/rad,  f_D'(α0) = {fdp:.5f} 1/rad,  1/(L/D) = {aero.ratios(a0)[1]:.6f}")
    a_lift = V_T * 2 * ZETA * flp / math.sqrt(3)
    a_drag = -V_T * 2 * ZETA * fdp * big_i / 3
    print(f"Analytic (ε = 0): lift {a_lift:.2f}, drag {a_drag:.2f}, total {a_lift + a_drag:.2f} m/s")
    # correction in ε (derived with θ as parameter; K = ∫ θ cos^{3/2}θ dθ, ∫ cos^{3/2}θ ln cos θ dθ = (ϖ/6)(8/3 − π)):
    # A ≈ (2ζ v_t/√3)(f_L' − ϖ f_D') + ε (√3 ζ v_t/2)[(ϖ/2)(π + 4/3) f_L' + (2ϖ² − 42 K) f_D']
    k_int = quad(lambda t: t * math.cos(t) ** 1.5, 0.0, math.pi / 2, epsabs=1e-14)[0]
    a0_cf = 2 * ZETA * V_T / math.sqrt(3) * (flp - varpi * fdp)
    a1_cf = math.sqrt(3) * ZETA * V_T / 2 * (varpi / 2 * (math.pi + 4 / 3) * flp + (2 * varpi**2 - 42 * k_int) * fdp)
    eps = aero.ratios(a0)[1]
    print(f"Closed form: A0 = {a0_cf:.3f}, A1 = {a1_cf:.2f} m/s, K = {k_int:.7f};  "
          f"L/D = 34: A ≈ A0 + A1 ε = {a0_cf + a1_cf * eps:.2f} m/s")

    for label, es in (("drag-free (ε = 0)", 0.0), ("ASK 21 (L/D = 34)", 1.0)):
        zb0 = boundary_z(0.0, es, aero)
        dmu = 1e-4
        slope = (boundary_z(dmu, es, aero) - boundary_z(-dmu, es, aero)) / (2 * dmu)
        print(f"{label}: v_b(Ω = ∞) = {V_T * zb0:.6f} m/s,  shift coefficient A = {V_T * slope:.2f} m/s")

    print("\nShift of the quasi-steady model at finite Ω (Ω·Δv, m/s):")
    zb0 = boundary_z(0.0, 1.0, aero)
    for om in (50, 200, 2000):
        dv = V_T * (boundary_z(1.0 / om, 1.0, aero) - zb0)
        print(f"  Ω = {om:5d}: Δv = {dv:.4f} m/s,  Ω·Δv = {om * dv:.2f}")

    print("\nSensitivity to ζ and α0 (L/D = 34, A):")
    for z in (0.3, 0.7):
        s = (boundary_z(1e-4, 1.0, aero, z) - boundary_z(-1e-4, 1.0, aero, z)) / 2e-4
        print(f"  ζ = {z}: A = {V_T * s:.2f} m/s")
    for a0_deg in (4.0, 8.0):
        ae = Aero(alpha0_deg=a0_deg)
        s = (boundary_z(1e-4, 1.0, ae) - boundary_z(-1e-4, 1.0, ae)) / 2e-4
        print(f"  α0 = {a0_deg}°: A = {V_T * s:.2f} m/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
