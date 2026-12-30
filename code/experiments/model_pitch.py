"""Glider model with pitch dynamics.

The Barba model assumes that the nose of the glider turns to the direction of the
velocity instantly: the angle of attack α is always the same and the lift is
proportional to (v/v_t)². Here the pitch angle ϑ is a separate state variable and
α = ϑ - γ changes freely (γ: direction of the velocity, the θ of Barba).

Dimensionless variables: w = v / v_t (Cartesian), τ = g t / v_t, q = dϑ/dτ.

    dw/dτ = (0, -1) + |w| [f_L(α) (-w_y, w_x) - f_D(α) (w_x, w_y)]
    dϑ/dτ = q
    dq/dτ = -Ω² |w|² sin(α - α0) - 2 ζ Ω |w| q

f_L and f_D are the ratios of the lift and drag coefficients to the lift
coefficient at trim; at α = α0, f_L = 1 and f_D = 1/(L/D). So if α ≡ α0, the
equations reduce exactly to the Cartesian Barba model.

Ω: pitch stiffness. At trim speed the angular frequency of the pitch oscillation is
ω = Ω g / v_t; for v_t = 25 m/s its period is about 16 / Ω seconds. Ω → ∞ gives the
Barba model. For Ω = 0, dq/dτ = 0 and the nose turns at the constant rate q(0); only with
q(0) = 0 does it keep a fixed direction (the model form of Yeaton, Socha & Ross 2017 and
Nave & Ross 2019). The runs here start with q(0) = (z0² - 1)/z0.
ζ: damping ratio of the pitch oscillation. The damping moment grows with the speed,
the restoring moment with the square of the speed.

The force coefficients are defined at every angle:
  - Attached flow: C_L = (a/2) sin 2α, C_D = C_D0 + k C_L².
  - Flat plate after stall: C_L = (C_D90/2) sin 2α, C_D = C_D0 + C_D90 sin² α.
  - The two are joined by a smooth transition around |sin α| = sin α_s.
C_D0 and k are chosen so that the equilibrium point is the best glide
(C_D0 = k C_L0²) and L/D is exactly 34.

These values are general assumptions, not values measured for the ASK 21:
a = 5.5 1/rad, α0 = 6°, α_s = 14°, C_D90 = 2, ζ = 0.5.
fp_lift: factor of the plate lift after stall (base value 1; tested with 0.5 and 0
in Experiment 12b).
The plate model is symmetric: it uses the same coefficients when the glider moves
backwards. The moment model sin(α - α0) is simple weathercock stability.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class Aero:
    a: float = 5.5
    alpha0_deg: float = 6.0
    stall_deg: float = 14.0
    cd90: float = 2.0
    sharp: float = 60.0
    ld: float = 34.0
    fp_lift: float = 1.0
    cd0: float = field(init=False)
    k: float = field(init=False)
    cl_trim: float = field(init=False)

    def __post_init__(self):
        cl0 = 0.5 * self.a * math.sin(2.0 * self.alpha0)

        def ld_error(cd0):
            cl, cd = self._raw(self.alpha0, cd0, cd0 / cl0**2)
            return cl / cd - self.ld

        cd0 = brentq(ld_error, 1e-5, 0.2, xtol=1e-15)
        object.__setattr__(self, "cd0", cd0)
        object.__setattr__(self, "k", cd0 / cl0**2)
        object.__setattr__(self, "cl_trim", self._raw(self.alpha0, cd0, cd0 / cl0**2)[0])

    @property
    def alpha0(self):
        return math.radians(self.alpha0_deg)

    def _raw(self, alpha, cd0, k):
        s2 = math.sin(2.0 * alpha)
        sa = math.sin(alpha)
        x = -self.sharp * (abs(sa) - math.sin(math.radians(self.stall_deg)))
        sig = 1.0 / (1.0 + math.exp(min(x, 700.0)))
        cl_att = 0.5 * self.a * s2
        cl = (1.0 - sig) * cl_att + sig * self.fp_lift * 0.5 * self.cd90 * s2
        cd = cd0 + (1.0 - sig) * k * cl_att**2 + sig * self.cd90 * sa * sa
        return cl, cd

    def coeffs(self, alpha):
        """(C_L, C_D)."""
        return self._raw(alpha, self.cd0, self.k)

    def ratios(self, alpha):
        """(f_L, f_D): ratios to the lift coefficient at equilibrium."""
        cl, cd = self.coeffs(alpha)
        return cl / self.cl_trim, cd / self.cl_trim


def make_rhs(omega, zeta, aero):
    a0 = aero.alpha0
    om2 = omega * omega

    def rhs(tau, s):
        wx, wy, th, q = s
        z = math.hypot(wx, wy)
        if z == 0.0:
            return [0.0, -1.0, q, 0.0]
        alpha = th - math.atan2(wy, wx)
        fl, fd = aero.ratios(alpha)
        return [z * (-fl * wy - fd * wx),
                -1.0 + z * (fl * wx - fd * wy),
                q,
                -om2 * z * z * math.sin(alpha - a0) - 2.0 * zeta * omega * z * q]

    return rhs


def initial_state(v0, v_t, aero):
    """State that starts at θ0 = 0, in equilibrium and with the turning rate of Barba."""
    z0 = v0 / v_t
    return [z0, 0.0, aero.alpha0, (z0 * z0 - 1.0) / z0]


def simulate(v0, omega, zeta, aero, v_t, tau_end, rtol=1e-9, method="LSODA"):
    return solve_ivp(make_rhs(omega, zeta, aero), (0.0, tau_end), initial_state(v0, v_t, aero),
                     method=method, rtol=rtol, atol=min(1e-11, rtol), dense_output=True)


def loop_index(sol, tau, aero):
    """Net rotation of the nose / 2π; equals the number of loops once the glider has settled."""
    wx, wy, th, _ = sol.sol(tau)
    return (th - aero.alpha0 - math.atan2(wy, wx)) / (2.0 * math.pi)


SUSTAINED = 99    # sustained looping
UNDECIDED = -99  # not settled at the end of the run


SPEED_BAND = 0.5  # settled: |v/v_t - 1| stays below this in the last sixth of the run


def outcome(v0, omega, zeta, aero, v_t, tau_end=150.0, speed_band=SPEED_BAND, **solver):
    """Number of loops (int); SUSTAINED if it still loops; UNDECIDED if it has not settled.

    The net nose turn is read at 2/3, 5/6 and all of the run. Sustained: it changes by at least
    one turn. Settled: the three values agree within 0.05 turn and the speed stays within
    speed_band of the trim speed in the last sixth (speed_band=None: only the turns are checked).
    """
    sol = simulate(v0, omega, zeta, aero, v_t, tau_end, **solver)
    if not sol.success:
        raise RuntimeError(f"Ω={omega}, ζ={zeta}, v0={v0}: {sol.message}")
    ks = [loop_index(sol, tau_end * f, aero) for f in (2.0 / 3.0, 5.0 / 6.0, 1.0)]
    kr = round(ks[-1])
    if abs(ks[-1] - ks[0]) >= 1.0:
        return SUSTAINED
    settled = all(abs(k - kr) < 0.05 for k in ks)
    if settled and speed_band is not None:
        w = sol.sol(np.linspace(tau_end * 5.0 / 6.0, tau_end, 500))
        settled = np.max(np.abs(np.hypot(w[0], w[1]) - 1.0)) < speed_band
    return int(kr) if settled else UNDECIDED
