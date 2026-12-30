"""Short check of f(t, u). Run: python tests/test_model.py

No numerical method is involved; only comparisons with values known by hand.
"""

import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import ASK21, G, LowSpeedWarning, SingularSpeedError, f, phugoid_period

V_T = ASK21.v_t
LD = ASK21.ld_ratio
TOL = 1e-12


def close(actual, expected):
    return np.allclose(actual, expected, rtol=TOL, atol=TOL)


def test_trim_without_drag_is_equilibrium():
    # v = v_t, theta = 0: L = W and D = 0, only horizontal motion remains.
    du = f(0.0, [V_T, 0.0, 0.0, 1000.0], drag=False)
    assert close(du, [0.0, 0.0, V_T, 0.0])


def test_trim_with_drag_only_slows_down():
    # Same point with drag: the only difference is dv/dt = -g/(L/D).
    du = f(0.0, [V_T, 0.0, 0.0, 1000.0])
    assert close(du, [-G / LD, 0.0, V_T, 0.0])


def test_steady_glide_is_equilibrium():
    # Steady glide: tan(theta) = -1/(L/D) and v = v_t sqrt(cos(theta)).
    # dv/dt = dtheta/dt = 0 must hold and dx/dy must give the glide ratio.
    theta = -math.atan(1.0 / LD)
    v = V_T * math.sqrt(math.cos(theta))
    du = f(0.0, [v, theta, 0.0, 1000.0])
    assert close(du[:2], [0.0, 0.0])
    assert math.isclose(du[2] / du[3], -LD, rel_tol=TOL)


def test_vertical_dive():
    # theta = -90 degrees: gravity acts fully on the speed, the cos term vanishes.
    du = f(0.0, [V_T, -math.pi / 2, 0.0, 1000.0], drag=False)
    assert close(du[:2], [G, G / V_T])
    assert close(du[3], -V_T)


def test_period_matches_notebook_example():
    # Notebook 01_02: period "about 47 seconds" for a trim speed of 200 knots.
    assert round(phugoid_period(200 * 0.514444)) == 47


def test_low_speed_warns_and_lipschitz_ratio_blows_up():
    # At theta = 0 the difference quotient between v = e and v = 2e grows like g/(2 e^2).
    for eps in (1.0, 0.1, 0.01):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", LowSpeedWarning)
            d1 = f(0.0, [eps, 0.0, 0.0, 0.0], drag=False)[1]
            d2 = f(0.0, [2 * eps, 0.0, 0.0, 0.0], drag=False)[1]
        ratio = abs(d1 - d2) / eps
        print(f"    eps = {eps:<5} ratio = {ratio:12.1f}   g/(2 eps^2) = {G / (2 * eps**2):12.1f}")
        assert ratio >= G / (2 * eps**2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f(0.0, [0.01, 0.0, 0.0, 0.0])
    assert any(issubclass(w.category, LowSpeedWarning) for w in caught)


def test_zero_speed_raises():
    for v in (0.0, -1.0):
        try:
            f(0.0, [v, 0.0, 0.0, 0.0])
        except SingularSpeedError:
            continue
        raise AssertionError(f"v = {v} should raise an error")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    print(f"ASK 21: v_t = {V_T:.2f} m/s, L/D = {LD:.0f}, "
          f"T = {phugoid_period(V_T):.2f} s\n")

    samples = [
        ("trim, level flight", [V_T, 0.0, 0.0, 1000.0]),
        ("above trim", [1.2 * V_T, 0.0, 0.0, 1000.0]),
        ("10 degree dive", [V_T, math.radians(-10), 0.0, 1000.0]),
    ]
    print(f"{'status':<18}{'drag':<7}du/dt = [dv, dtheta, dx, dy]")
    for name, u in samples:
        for drag in (False, True):
            print(f"{name:<18}{str(drag):<7}{f(0.0, u, drag=drag)}")
    print()

    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, test in tests:
        print(f"{name}")
        test()
        print("    ok")
    print(f"\n{len(tests)} tests passed.")
