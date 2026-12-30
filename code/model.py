"""Phugoid glider model (Barba, numerical-mooc, Lesson 01_03).

State vector u = [v, theta, x, y]:

    dv/dt     = -g sin(theta) - (C_D/C_L) (g/v_t^2) v^2
    dtheta/dt = -(g/v) cos(theta) + (g/v_t^2) v
    dx/dt     = v cos(theta)
    dy/dt     = v sin(theta)

Assumption of the model: C_L and C_D are constant, so L/W = v^2/v_t^2 and L/D is
constant. Stall is not modelled.

References
----------
[1] Barba et al., numerical-mooc, notebooks lessons/01_phugoid/01_02 and 01_03:
    equations, L/W = v^2/v_t^2 and T = pi sqrt(2) v_t / g.
    https://github.com/numerical-mooc/numerical-mooc
[2] Alexander Schleicher GmbH & Co. (manufacturer), ASK 21 brochure (2015), p. 1:
    "Best glide ratio (~90 km/h) 34".
    https://www.alexander-schleicher.de/wp-content/uploads/2015/04/AS-Einzelprosp-ASK-21-2015-k.pdf
    The product page also gives L/D = 34 but does not state the speed:
    https://www.alexander-schleicher.de/en/flugzeuge/ask-21/

Not verified: the manufacturer gives the speed as an approximate value (~90 km/h).
The mass for L/D = 34, and whether the speed is IAS or TAS, are not stated. The
values were not compared with the speed polar in the flight manual.
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np

G = 9.81  # gravitational acceleration (m/s^2)

# A warning is issued when v < V_WARN_FRACTION * v_t. At this limit g/v^2 is
# 100 times the value of g/v_t^2 at trim speed.
V_WARN_FRACTION = 0.1


class SingularSpeedError(ValueError):
    """v <= 0: dtheta/dt is undefined, the model cannot be used at this point."""


class LowSpeedWarning(UserWarning):
    """v close to 0: the Lipschitz constant is very large, results are not reliable."""


@dataclass(frozen=True)
class GliderParams:
    """Glider parameters.

    v_t      : trim speed (m/s), the speed at which L = W
    ld_ratio : L/D = C_L/C_D (dimensionless)
    g        : gravitational acceleration (m/s^2)
    """

    v_t: float
    ld_ratio: float
    g: float = G


# v_t is the best-glide speed given by the manufacturer [2], so the constant
# C_L/C_D belongs to the flight condition where L/D really is 34.
ASK21 = GliderParams(v_t=90.0 / 3.6, ld_ratio=34.0)


def lipschitz_bound(v, params=ASK21):
    """Upper bound for |d(dtheta/dt)/dv|: g/v^2 + g/v_t^2 (|cos(theta)| <= 1)."""
    return params.g / v**2 + params.g / params.v_t**2


def check_speed(v, params=ASK21):
    """Raises an error if v <= 0, warns if v is far below the trim speed."""
    if v <= 0.0:
        raise SingularSpeedError(
            f"v = {v} m/s: dtheta/dt = -(g/v)cos(theta) is undefined (v > 0 is required)."
        )
    if v < V_WARN_FRACTION * params.v_t:
        warnings.warn(
            f"v = {v:.3g} m/s is close to the singularity at v = 0: "
            f"Lipschitz bound is about {lipschitz_bound(v, params):.3g} 1/m.",
            LowSpeedWarning,
            stacklevel=3,
        )


def f(t, u, params=ASK21, drag=True):
    """Right-hand side of the system, du/dt = f(t, u).

    The system is autonomous; t is there only for the common f(t, u) interface
    of the methods. drag=False sets C_D/C_L = 0 (no drag).
    """
    v, theta, x, y = u
    check_speed(v, params)

    g, v_t = params.g, params.v_t
    cd_over_cl = 1.0 / params.ld_ratio if drag else 0.0

    return np.array([
        -g * math.sin(theta) - cd_over_cl * g / v_t**2 * v**2,
        -g / v * math.cos(theta) + g / v_t**2 * v,
        v * math.cos(theta),
        v * math.sin(theta),
    ])


def f_cartesian(t, w, params=ASK21, drag=True):
    """The same system with w = [v_x, v_y, x, y]; not singular at v = 0.

    v_x = v cos(theta), v_y = v sin(theta). Used only for the reference solution.
    """
    vx, vy, x, y = w
    g, v_t = params.g, params.v_t
    k = g / v_t**2
    cd_over_cl = 1.0 / params.ld_ratio if drag else 0.0
    v = math.hypot(vx, vy)

    return np.array([
        -cd_over_cl * k * v * vx - k * v * vy,
        -g - cd_over_cl * k * v * vy + k * v * vx,
        vx,
        vy,
    ])


def energy(u, params=ASK21):
    """Energy per unit mass, E = v^2/2 + g y; conserved without drag.

    u can be a single state or an array whose rows are states.
    """
    u = np.asarray(u)
    return 0.5 * u[..., 0]**2 + params.g * u[..., 3]


def invariant_k(u, params=ASK21):
    """K = v cos(theta) - v^3/(3 v_t^2); conserved without drag."""
    u = np.asarray(u)
    v, theta = u[..., 0], u[..., 1]
    return v * np.cos(theta) - v**3 / (3.0 * params.v_t**2)


def phugoid_period(v_t, g=G):
    """Theoretical phugoid period T = pi sqrt(2) v_t / g (s).

    Valid without drag and for small oscillations about trim [1].
    """
    return math.pi * math.sqrt(2.0) * v_t / g


def invariants_polar(u, params=ASK21):
    """Conserved quantities (E, K) without drag and their gradients, u = [v, theta, x, y].

    For the projection method: returns the values (2,) and the Jacobian (2, 4).
    """
    v, theta = u[0], u[1]
    g, v_t = params.g, params.v_t
    values = np.array([0.5 * v**2 + g * u[3], v * math.cos(theta) - v**3 / (3.0 * v_t**2)])
    grads = np.array([
        [v, 0.0, 0.0, g],
        [math.cos(theta) - v**2 / v_t**2, -v * math.sin(theta), 0.0, 0.0],
    ])
    return values, grads


def invariants_cartesian(w, params=ASK21):
    """The same (E, K) with w = [v_x, v_y, x, y]: E = v^2/2 + g y, K = v_x - v^3/(3 v_t^2)."""
    vx, vy = w[0], w[1]
    g, v_t = params.g, params.v_t
    v = math.hypot(vx, vy)
    values = np.array([0.5 * v**2 + g * w[3], vx - v**3 / (3.0 * v_t**2)])
    grads = np.array([
        [vx, vy, 0.0, g],
        [1.0 - v * vx / v_t**2, -v * vy / v_t**2, 0.0, 0.0],
    ])
    return values, grads
