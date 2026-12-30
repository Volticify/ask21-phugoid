"""Order checks of the methods. Run: python tests/test_methods.py

Uses the problem u' = -2 t u with a known exact solution and a two-dimensional
harmonic oscillator, both independent of the model: if a method is correct here,
the results in the experiments are a property of the model, not a coding error.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from methods import FIXED_STEP_METHODS, implicit_midpoint, projected, rkf45
from model import ASK21, energy, f, f_cartesian, invariant_k, invariants_cartesian, invariants_polar

EXPECTED_ORDER = {"Euler": 1, "Modified Euler": 2, "RK4": 4, "ABM4": 4, "Trapezoidal": 2}


def scalar(t, u):
    return -2.0 * t * u


def oscillator(t, u):
    return np.array([u[1], -u[0]])


def observed_order(method, rhs, u0, exact, t_end):
    errors = [
        np.max(np.abs(method(rhs, (0.0, t_end), u0, dt).u[-1] - exact))
        for dt in (0.02, 0.01)
    ]
    return math.log2(errors[0] / errors[1])


def test_fixed_step_orders():
    for name, method in FIXED_STEP_METHODS.items():
        p1 = observed_order(method, scalar, np.array([1.0]), np.array([math.exp(-1.0)]), 1.0)
        p2 = observed_order(
            method, oscillator, np.array([1.0, 0.0]), np.array([math.cos(2.0), -math.sin(2.0)]), 2.0
        )
        print(f"    {name:<15} scalar: {p1:.2f}   oscillator: {p2:.2f}   expected: {EXPECTED_ORDER[name]}")
        assert abs(p1 - EXPECTED_ORDER[name]) < 0.25
        assert abs(p2 - EXPECTED_ORDER[name]) < 0.25


def test_rkf45_meets_tolerance():
    exact = math.exp(-4.0)
    sol = rkf45(scalar, (0.0, 2.0), np.array([1.0]), tol=1e-8)
    assert sol.status == "ok"
    assert sol.t[-1] == 2.0
    assert abs(sol.u[-1, 0] - exact) < 1e-6


def test_cartesian_form_matches_polar_form():
    v, theta = 18.0, 0.4
    c, s = math.cos(theta), math.sin(theta)
    du = f(0.0, [v, theta, 0.0, 100.0])
    dw = f_cartesian(0.0, [v * c, v * s, 0.0, 100.0])
    assert np.allclose(dw[0], du[0] * c - v * s * du[1])
    assert np.allclose(dw[1], du[0] * s + v * c * du[1])
    assert np.allclose(dw[2:], du[2:])


def test_invariants_have_zero_rate_without_drag():
    u = np.array([31.0, -0.6, 0.0, 900.0])
    du = f(0.0, u, drag=False)
    eps = 1e-6
    assert abs((energy(u + eps * du) - energy(u - eps * du)) / (2 * eps)) < 1e-6
    assert abs((invariant_k(u + eps * du) - invariant_k(u - eps * du)) / (2 * eps)) < 1e-6
    assert math.isclose(invariant_k([ASK21.v_t, 0.0, 0.0, 0.0]), 2.0 * ASK21.v_t / 3.0)



def test_implicit_midpoint_order_and_energy():
    p1 = observed_order(implicit_midpoint, scalar, np.array([1.0]), np.array([math.exp(-1.0)]), 1.0)
    p2 = observed_order(
        implicit_midpoint, oscillator, np.array([1.0, 0.0]), np.array([math.cos(2.0), -math.sin(2.0)]), 2.0
    )
    print(f"    Midpoint        scalar: {p1:.2f}   oscillator: {p2:.2f}   expected: 2")
    assert abs(p1 - 2) < 0.25 and abs(p2 - 2) < 0.25
    # E = v^2/2 + g y is quadratic: midpoint conserves it to the level of the Newton tolerance.
    u0 = np.array([30.0, 0.0, 0.0, 1000.0])
    sol = implicit_midpoint(lambda t, u: f(t, u, drag=False), (0.0, 20.0), u0, 0.1)
    assert sol.status == "ok"
    assert np.max(np.abs(energy(sol.u) - energy(u0))) < 1e-9 * energy(u0)


def test_projection_keeps_both_invariants():
    u0 = np.array([30.0, 0.0, 0.0, 1000.0])
    rhs = lambda t, u: f(t, u, drag=False)
    # At dt = 0.1 the local error of Euler at the point of lowest speed is too large for
    # the projection to converge; this must be reported as "diverged".
    assert projected("Euler", invariants_polar)(rhs, (0.0, 20.0), u0, 0.1).status == "diverged"
    for base in ("Euler", "RK4"):
        sol = projected(base, invariants_polar)(rhs, (0.0, 20.0), u0, 0.05)
        assert sol.status == "ok"
        assert np.max(np.abs(energy(sol.u) - energy(u0))) < 1e-10 * energy(u0)
        assert np.max(np.abs(invariant_k(sol.u) - invariant_k(u0))) < 1e-10
    w0 = np.array([30.0, 0.0, 0.0, 1000.0])
    sol = projected("RK4", invariants_cartesian)(lambda t, w: f_cartesian(t, w, drag=False), (0.0, 20.0), w0, 0.1)
    k = np.array([invariants_cartesian(w)[0][1] for w in sol.u])
    assert np.max(np.abs(k - k[0])) < 1e-10


def test_invariant_gradients_match_finite_differences():
    for fun, u in ((invariants_polar, np.array([27.0, 0.7, 5.0, 900.0])),
                   (invariants_cartesian, np.array([20.0, -9.0, 5.0, 900.0]))):
        _, grads = fun(u)
        for j in range(4):
            e = np.zeros(4)
            e[j] = 1e-6
            fd = (fun(u + e)[0] - fun(u - e)[0]) / 2e-6
            assert np.allclose(grads[:, j], fd, atol=1e-6)


def test_solver_step_and_parameter_guards():
    rk4 = FIXED_STEP_METHODS["RK4"]
    # must work with n=1 when dt > t_span (no division by zero)
    sol_big_dt = rk4(scalar, (0.0, 1.0), np.array([1.0]), dt=3.0)
    assert sol_big_dt.status == "ok" and len(sol_big_dt.t) == 2

    # an interval of zero length must return cleanly
    sol_zero = rk4(scalar, (0.0, 0.0), np.array([1.0]), dt=0.1)
    assert sol_zero.status == "ok" and len(sol_zero.t) == 1

    # fixed-step parameters that are not valid must raise ValueError
    for bad_args in (
        ((0.0, 1.0), 0.0),
        ((0.0, 1.0), -0.1),
        ((1.0, 0.0), 0.1),
    ):
        try:
            rk4(scalar, bad_args[0], np.array([1.0]), dt=bad_args[1])
            raise AssertionError(f"ValueError expected: {bad_args}")
        except ValueError:
            pass

    # parameter guards of rkf45 and the hmax limit
    sol_clamp = rkf45(scalar, (0.0, 0.5), np.array([1.0]), tol=1e-6, h0=2.0, hmin=1e-8, hmax=0.25)
    assert sol_clamp.status == "ok" and sol_clamp.t[-1] == 0.5
    assert np.max(np.diff(sol_clamp.t)) <= 0.25 + 1e-12

    for kwargs in (
        dict(tol=0.0),
        dict(tol=1e-6, h0=0.0),
        dict(tol=1e-6, hmin=0.0),
        dict(tol=1e-6, hmin=0.5, hmax=0.1),
    ):
        try:
            rkf45(scalar, (0.0, 1.0), np.array([1.0]), **kwargs)
            raise AssertionError(f"ValueError expected: {kwargs}")
        except ValueError:
            pass

if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, test in tests:
        print(name)
        test()
        print("    ok")
    print(f"\n{len(tests)} tests passed.")
