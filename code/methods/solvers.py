"""IVP solvers in the style of Burden & Faires, Numerical Analysis (9th ed.).

The fixed-step methods have the signature method(f, t_span, u0, dt).
The SingularSpeedError that the model raises at v <= 0 stops the solution: the
result up to that time is returned with status="singular". This lets the
experiments measure where a method stops.
"""

from dataclasses import dataclass

import numpy as np

from model import SingularSpeedError


@dataclass
class Solution:
    """t: times, u: array whose rows are states, nfev: number of f calls."""

    t: np.ndarray
    u: np.ndarray
    nfev: int
    status: str = "ok"  # "ok", "singular", "diverged" or "hmin"


class _Counted:
    """Wraps f and counts how many times it is called."""

    def __init__(self, f):
        self.f = f
        self.n = 0

    def __call__(self, t, u):
        self.n += 1
        return self.f(t, u)


def _grid(t_span, dt):
    """Uniform grid with a spacing close to dt that ends exactly at t_end."""
    t0, t_end = float(t_span[0]), float(t_span[1])
    if not (np.isfinite(t0) and np.isfinite(t_end) and np.isfinite(dt)):
        raise ValueError(f"Time interval or step is not finite: t_span={t_span}, dt={dt}")
    if dt <= 0.0:
        raise ValueError(f"The step size must satisfy dt > 0 (given: {dt}).")
    if t_end < t0:
        raise ValueError(f"t_span[1] >= t_span[0] is required (given: {t_span}).")
    if t_end == t0:
        return np.array([t0], dtype=float), 0.0
    n = max(1, int(round((t_end - t0) / dt)))
    return np.linspace(t0, t_end, n + 1), (t_end - t0) / n


def _march(step, f, t_span, u0, dt):
    """Fixed-step loop. step(i, t, u, h) returns state i+1 of the array."""
    fc = _Counted(f)
    t, h = _grid(t_span, dt)
    u = np.empty((len(t), len(u0)))
    u[0] = u0
    status = "ok"
    i = 0
    try:
        for i in range(len(t) - 1):
            u[i + 1] = step(fc, i, t, u, h)
            if not np.all(np.isfinite(u[i + 1])):
                status = "diverged"
                break
    except SingularSpeedError:
        status = "singular"
        return Solution(t[: i + 1], u[: i + 1], fc.n, status)
    if status == "diverged":
        return Solution(t[: i + 1], u[: i + 1], fc.n, status)
    return Solution(t, u, fc.n, status)


def euler(f, t_span, u0, dt):
    """Euler: order 1, 1 f call per step."""

    def step(fc, i, t, u, h):
        return u[i] + h * fc(t[i], u[i])

    return _march(step, f, t_span, u0, dt)


def modified_euler(f, t_span, u0, dt):
    """Modified Euler (Heun): order 2, 2 f calls per step."""

    def step(fc, i, t, u, h):
        k1 = fc(t[i], u[i])
        k2 = fc(t[i] + h, u[i] + h * k1)
        return u[i] + h / 2.0 * (k1 + k2)

    return _march(step, f, t_span, u0, dt)


def _rk4_step(fc, t, u, h):
    k1 = fc(t, u)
    k2 = fc(t + h / 2.0, u + h / 2.0 * k1)
    k3 = fc(t + h / 2.0, u + h / 2.0 * k2)
    k4 = fc(t + h, u + h * k3)
    return u + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rk4(f, t_span, u0, dt):
    """Classical RK4: order 4, 4 f calls per step."""

    def step(fc, i, t, u, h):
        return _rk4_step(fc, t[i], u[i], h)

    return _march(step, f, t_span, u0, dt)


def abm4(f, t_span, u0, dt):
    """Adams-Bashforth-Moulton PECE: order 4, 2 f calls per step.

    The first three steps use RK4 (starting procedure).
    """
    history = []

    def step(fc, i, t, u, h):
        if i < 3:
            history.append(fc(t[i], u[i]))
            return _rk4_step(fc, t[i], u[i], h)
        fn = fc(t[i], u[i])
        history.append(fn)
        f3, f2, f1, f0 = history[-4:]
        predicted = u[i] + h / 24.0 * (55.0 * f0 - 59.0 * f1 + 37.0 * f2 - 9.0 * f3)
        fp = fc(t[i + 1], predicted)
        return u[i] + h / 24.0 * (9.0 * fp + 19.0 * f0 - 5.0 * f1 + f2)

    return _march(step, f, t_span, u0, dt)


def _jacobian_fd(fc, t, u, f0):
    """Finite-difference Jacobian; each column costs one f call."""
    n = len(u)
    jac = np.empty((n, n))
    for j in range(n):
        eps = 1e-7 * max(1.0, abs(u[j]))
        pert = u.copy()
        pert[j] += eps
        jac[:, j] = (fc(t, pert) - f0) / eps
    return jac


def trapezoid(f, t_span, u0, dt, newton_tol=1e-10, newton_iter=20):
    """Implicit trapezoidal rule: order 2, simplified Newton in every step.

    The Jacobian is computed once per step, starting from the Euler prediction.
    """

    def step(fc, i, t, u, h):
        fn = fc(t[i], u[i])
        jac = _jacobian_fd(fc, t[i], u[i], fn)
        lhs = np.eye(len(fn)) - h / 2.0 * jac
        w = u[i] + h * fn
        for _ in range(newton_iter):
            residual = w - u[i] - h / 2.0 * (fn + fc(t[i + 1], w))
            delta = np.linalg.solve(lhs, -residual)
            w = w + delta
            if np.max(np.abs(delta) / (1.0 + np.abs(w))) < newton_tol:
                return w
        return np.full_like(w, np.nan)

    return _march(step, f, t_span, u0, dt)


def implicit_midpoint(f, t_span, u0, dt, newton_tol=1e-12, newton_iter=20):
    """Implicit midpoint rule: w = u + h f(t + h/2, (u + w)/2), order 2.

    Conserves quadratic invariants (e.g. E = v^2/2 + g y) exactly
    (Hairer, Lubich and Wanner, Geometric Numerical Integration, Section IV.2).
    Newton is the same as in the trapezoidal rule.
    """

    def step(fc, i, t, u, h):
        tm = t[i] + h / 2.0
        fn = fc(t[i], u[i])
        jac = _jacobian_fd(fc, t[i], u[i], fn)
        lhs = np.eye(len(fn)) - h / 2.0 * jac
        w = u[i] + h * fn
        for _ in range(newton_iter):
            residual = w - u[i] - h * fc(tm, 0.5 * (u[i] + w))
            delta = np.linalg.solve(lhs, -residual)
            w = w + delta
            if np.max(np.abs(delta) / (1.0 + np.abs(w))) < newton_tol:
                return w
        return np.full_like(w, np.nan)

    return _march(step, f, t_span, u0, dt)


def project(u, constraint, target, tol=1e-13, max_iter=10):
    """Pulls u back to the surface constraint(u) = target in the normal direction.

    Standard projection (Hairer, Lubich and Wanner, Geometric Numerical Integration,
    Section IV.4): w = u + G(u)^T lambda; lambda is found with Newton from the
    equations g(w) = target. constraint(u) -> (values, Jacobian). If Newton does
    not converge, NaN is returned and _march marks the solution as "diverged".
    """
    _, direction = constraint(u)
    w = u.copy()
    for _ in range(max_iter):
        values, grads = constraint(w)
        residual = values - target
        if np.max(np.abs(residual) / (1.0 + np.abs(target))) < tol:
            return w
        w = w + direction.T @ np.linalg.solve(grads @ direction.T, -residual)
    return np.full_like(w, np.nan)


def projected(base, constraint):
    """Wraps a fixed-step method so that it projects after every step.

    base: "Euler" or "RK4". The target values come from the initial condition.
    The projection does not call f; nfev is the cost of the base method only.
    If the error of the base step is large compared with the curvature of the
    conserved surface, Newton may not converge; the solution then stops with
    "diverged".
    """

    def method(f, t_span, u0, dt):
        target = constraint(np.asarray(u0, dtype=float))[0]

        def step(fc, i, t, u, h):
            if base == "Euler":
                trial = u[i] + h * fc(t[i], u[i])
            else:
                trial = _rk4_step(fc, t[i], u[i], h)
            return project(trial, constraint, target)

        return _march(step, f, t_span, u0, dt)

    return method


# Fehlberg 4(5) coefficients
_C = (0.0, 1 / 4, 3 / 8, 12 / 13, 1.0, 1 / 2)
_A = (
    (),
    (1 / 4,),
    (3 / 32, 9 / 32),
    (1932 / 2197, -7200 / 2197, 7296 / 2197),
    (439 / 216, -8.0, 3680 / 513, -845 / 4104),
    (-8 / 27, 2.0, -3544 / 2565, 1859 / 4104, -11 / 40),
)
_B4 = np.array((25 / 216, 0.0, 1408 / 2565, 2197 / 4104, -1 / 5, 0.0))
_B5 = np.array((16 / 135, 0.0, 6656 / 12825, 28561 / 56430, -9 / 50, 2 / 55))


def rkf45(f, t_span, u0, tol, h0=0.1, hmin=1e-10, hmax=1.0):
    """Runge-Kutta-Fehlberg: the 4th-order solution advances, the 5th order measures the error.

    The error is measured with max|e_i|/(1+|u_i|). A trial step that hits the
    singular point is rejected and reduced; if the step falls below hmin, the
    result is returned with status="hmin".
    """
    fc = _Counted(f)
    t, t_end = float(t_span[0]), float(t_span[1])
    if not (
        np.isfinite(t)
        and np.isfinite(t_end)
        and np.isfinite(tol)
        and np.isfinite(h0)
        and np.isfinite(hmin)
        and np.isfinite(hmax)
    ):
        raise ValueError("The time interval, tolerance and step limits of rkf45 must be finite.")
    if t_end < t:
        raise ValueError(f"t_span[1] >= t_span[0] is required (given: {t_span}).")
    if tol <= 0.0:
        raise ValueError(f"tol > 0 is required (given: {tol}).")
    if hmin <= 0.0 or hmin > hmax:
        raise ValueError(f"0 < hmin <= hmax is required (hmin={hmin}, hmax={hmax}).")
    if h0 <= 0.0:
        raise ValueError(f"h0 > 0 is required (given: {h0}).")

    u = np.array(u0, dtype=float)
    ts, us = [t], [u.copy()]
    if t_end == t:
        return Solution(np.array(ts), np.array(us), 0, "ok")

    h = min(float(h0), float(hmax), t_end - t)

    while t < t_end:
        h = min(h, t_end - t)
        k = np.empty((6, len(u)))
        try:
            for s in range(6):
                stage = u + h * sum((a * k[j] for j, a in enumerate(_A[s])), np.zeros_like(u))
                k[s] = fc(t + _C[s] * h, stage)
        except SingularSpeedError:
            h *= 0.5
            if h < hmin:
                return Solution(np.array(ts), np.array(us), fc.n, "hmin")
            continue

        u4 = u + h * (_B4 @ k)
        u5 = u + h * (_B5 @ k)
        err = np.max(np.abs(u5 - u4) / (1.0 + np.abs(u4)))

        if err <= tol:
            t += h
            u = u4
            ts.append(t)
            us.append(u.copy())
        factor = 4.0 if err == 0.0 else min(4.0, max(0.1, 0.84 * (tol / err) ** 0.25))
        h = min(hmax, h * factor)
        if t < t_end and h < hmin:
            return Solution(np.array(ts), np.array(us), fc.n, "hmin")

    return Solution(np.array(ts), np.array(us), fc.n, "ok")


FIXED_STEP_METHODS = {
    "Euler": euler,
    "Modified Euler": modified_euler,
    "RK4": rk4,
    "ABM4": abm4,
    "Trapezoidal": trapezoid,
}
