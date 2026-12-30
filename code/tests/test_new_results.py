"""Regression and verification tests for the new results (Experiments 9–14)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

EXP_DIR = Path(__file__).resolve().parent.parent / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import exp11b_second_order as e11b  # noqa: E402
import exp11c_boundary_law as e11c  # noqa: E402
import exp12e_chaotic_looping as e12e  # noqa: E402
import exp13_shooting as e13  # noqa: E402
import exp14_pitch_shooting as e14  # noqa: E402
import exp9_loop_map as e9  # noqa: E402
from model_pitch import SUSTAINED, UNDECIDED, Aero, initial_state, make_rhs, outcome  # noqa: E402

VT = 25.0
LD = 34.0
EPS = 1.0 / LD


def test_lemniscate_c1_coefficient():
    c1 = (math.sqrt(3.0) / 2.0) * e11b.VARPI * VT
    assert abs(c1 - 56.769) < 0.002


def test_ask21_loop_boundaries_and_formulas():
    bnds = e11b.boundaries_(EPS, 4) * VT
    assert abs(bnds[0] - 44.988344) < 1e-4
    assert abs(bnds[1] - 49.063250) < 1e-4
    assert abs(bnds[2] - 54.188363) < 1e-4

    v1 = VT * (math.sqrt(3.0) + EPS * e11b.a(1))
    v2 = v1 + VT * (EPS ** 2) * e11b.b(1)
    assert abs(v1 - bnds[0]) < 0.02
    assert abs(v2 - bnds[0]) < 0.002


def test_high_speed_exponential_law():
    z = e11b.boundaries_(EPS, 4)
    q3 = (z[3] ** 2 - 2.0) / (z[2] ** 2 - 2.0)
    local_exp = math.log(q3) / (4.0 * math.pi * EPS)
    assert abs(local_exp - 1.0) < 0.01


def test_barba_shooting_secant_fast_convergence():
    bnds = e11b.boundaries_(EPS, 1)
    zd = bnds[0]
    z1 = math.sqrt(3.0) + EPS * e11b.a(1)
    e13.COUNTER["nfev"] = 0
    it = e13.secant(1, z1, z1 + 0.05 / VT)
    assert abs(it[-1] - zd) * VT < 1e-10
    assert (len(it) + 2) <= 7


@pytest.mark.parametrize(
    "omega,expected_v",
    [
        (200.0, 45.69525495),
        (100.0, 46.38868784),
        (50.0, 47.73879308),
        (25.0, 50.31039460),
    ],
)
def test_pitch_model_shooting_all_omegas(omega, expected_v):
    aero = Aero(ld=LD)
    rhs = make_rhs(omega, 0.5, aero)
    v_ref = e14.reference_boundary(omega, aero, rhs)
    assert abs(v_ref - expected_v) < 1e-6

    v_init = e14.V_B_INF + e14.A_CLOSED / omega
    e14.COUNTER["nfev"] = 0
    v_last, path_ = e14.secant(v_init, v_init + 0.05, omega, aero, rhs)
    assert abs(v_last - v_ref) < 1e-7
    assert (len(path_) + 2) <= 10


def test_pitch_model_shooting_matches_shift_law():
    aero = Aero(ld=LD)
    omega = 50.0
    rhs = make_rhs(omega, 0.5, aero)
    v_ref = e14.reference_boundary(omega, aero, rhs)
    assert v_ref > e14.V_B_INF + 2.0
    assert abs((v_ref - e14.V_B_INF) - e14.A_CLOSED / omega) < 0.15


def test_chaotic_tumbling_lyapunov_sign():
    aero = Aero(ld=LD)
    rhs = make_rhs(8.0, 0.50, aero)
    _, lam_tumble_s, _, _ = e12e.benettin_lyapunov(rhs, 55.0, aero, tau_trans=120.0, dt=2.0, n_steps=80)
    _, lam_glide_s, _, _ = e12e.benettin_lyapunov(rhs, 30.0, aero, tau_trans=120.0, dt=2.0, n_steps=60)
    assert lam_tumble_s > 0.005
    assert lam_glide_s < 0.0


def test_shooting_error_guards(monkeypatch):
    aero = Aero(ld=LD)
    rhs50 = make_rhs(50.0, 0.5, aero)

    with pytest.raises(ValueError):
        e14.g_pitch(20.0, 50.0, aero=aero, rhs=rhs50)
    with pytest.raises(ValueError):
        e14.g_pitch(47.0, -10.0, aero=aero, rhs=rhs50)
    with pytest.raises(RuntimeError):
        e14.secant(47.0, 47.0, 50.0, aero, rhs50)

    # no event found (e.g. very short integration / empty y_events)
    class _EmptyEv:
        success = True
        status = 0
        message = ""
        nfev = 1
        y_events = [[]]

    monkeypatch.setattr(e14, "solve_ivp", lambda *a, **kw: _EmptyEv())
    with pytest.raises(RuntimeError):
        e14.g_pitch(47.0, 50.0, aero=aero, rhs=rhs50)

    # zero-denominator guard of the secant in Experiment 13
    with pytest.raises(RuntimeError):
        e13.secant(1, 1.8, 1.8)


def test_chaotic_tumbling_pw5_and_poincare_filter():
    aero = Aero(ld=LD)
    rhs_pw = make_rhs(6.1078, 0.4408, aero)
    bottoms, _ = e12e.poincare_bottoms(rhs_pw, 55.0, aero, tau_end=420.0, tau_trans=120.0)
    assert len(bottoms) >= 20
    assert (bottoms > 0.0).all()
    _, lam_pw_s, _, _ = e12e.benettin_lyapunov(rhs_pw, 55.0, aero, tau_trans=120.0, dt=2.0, n_steps=80)
    assert lam_pw_s > 0.005


def test_benettin_glide_calibration_matches_jacobian():
    aero = Aero(ld=LD)
    rhs = make_rhs(8.0, 0.50, aero)
    lam_glide_d, _, _, _ = e12e.benettin_lyapunov(rhs, 30.0, aero, tau_trans=160.0, dt=2.0, n_steps=120)
    re_ph_d, _, _, res_eq = e12e.linear_glide_decay(8.0, 0.50, aero)
    assert res_eq < 1e-10
    assert abs(lam_glide_d - re_ph_d) < 0.003


def test_exp14_independent_bracket_and_radau_dop853_agreement():
    aero = Aero(ld=LD)
    rhs100 = make_rhs(100.0, 0.5, aero)
    lo, hi = e14.estimate_interval(100.0, aero, rhs100)
    assert lo < 46.38868784 < hi
    v_init = e14.V_B_INF + e14.A_CLOSED / 100.0
    v_radau, _ = e14.secant(v_init, v_init + 0.05, 100.0, aero, rhs100, method="Radau", rtol=1e-10, atol=1e-12)
    v_dop, _ = e14.secant(v_init, v_init + 0.05, 100.0, aero, rhs100, method="DOP853", rtol=1e-10, atol=1e-12)
    assert abs(v_radau - v_dop) < 1e-7


# ---- Tests added after the pre-submission review


def test_backward_run_stops_at_the_last_boundary():
    z4 = e11b.boundaries_(EPS, 4)
    n4 = e11b.COUNTER["nfev"]
    z16 = e11b.boundaries_(EPS, 16)
    n16 = e11b.COUNTER["nfev"]
    assert len(z16) == 16 and np.all(np.diff(z16) > 0.0)
    assert np.allclose(z4, z16[:4], rtol=0.0, atol=1e-13)  # the same trajectory, stopped earlier
    assert n4 < n16 < 20000


@pytest.mark.parametrize("q0", [None, 0.0])
def test_omega_zero_turns_at_the_initial_rate(q0):
    aero = Aero(ld=LD)
    s0 = initial_state(50.0, VT, aero)
    if q0 is not None:
        s0[3] = q0
    sol = solve_ivp(make_rhs(0.0, 0.5, aero), (0.0, 5.0), s0, method="DOP853", rtol=1e-10, atol=1e-12)
    assert sol.success
    assert abs((sol.y[2, -1] - s0[2]) - 5.0 * s0[3]) < 1e-9  # dq/dτ = 0: the nose turns at the constant rate q(0)


def test_loop_counters_agree_on_the_counting_cut():
    # A start exactly at the apex (θ0 = 180°) must not be counted as a loop.
    for v in (20.0, 45.0, 60.0, 80.0):
        on_cut = e9.loops_dop853((-v, 0.0))
        below = e9.loops_dop853((-v, -1e-9))
        above = e9.loops_dop853((-v, 1e-9))
        assert on_cut == below == above - 1


def test_loop_count_formula_just_beside_the_second_boundary():
    z = e11b.boundaries_(EPS, 3)
    b2 = e11c.closed_11b(2, 34)

    def count(v):
        q = ((v / VT) ** 2 - 2.0) / (b2 ** 2 - 2.0)
        return 2 + math.floor(LD / (4.0 * math.pi) * math.log(q))

    assert VT * b2 < VT * z[1]  # the estimate lies below the numerical boundary, so there is no tie
    assert count(math.ceil(100 * VT * z[1]) / 100) == 2
    assert count(VT * z[2] + 1.03) == 3


def test_exp13_never_sees_the_reference():
    for n, z_ref in zip((1, 2, 3), e11b.boundaries_(EPS, 3)):
        z2 = math.sqrt(3.0) + EPS * e11b.a(n) + EPS ** 2 * e11b.b(n)
        half = e13.HALF_WIDTH / VT
        mid = e13.bisection(n, z2 - half, z2 + half)
        it = e13.secant(n, z2, z2 + 0.05 / VT)
        assert abs(mid[-1] - z_ref) * VT < 1.01e-10
        assert abs(it[-1] - z_ref) * VT < 1e-10
        assert len(it) + 2 <= 8 < len(mid)
    with pytest.raises(RuntimeError):
        e13.bisection(1, 1.9, 1.95)  # no sign change: must raise, not return a number


def test_outcome_needs_a_settled_speed():
    aero = Aero(ld=LD)
    # ζ = 0.8, Ω = 6: no net turns any more, but the speed still swings strongly
    assert outcome(45.0, 6.0, 0.8, aero, VT) == UNDECIDED
    assert outcome(45.0, 6.0, 0.8, aero, VT, speed_band=None) != UNDECIDED
    assert outcome(47.0, 50.0, 0.5, aero, VT) == 0
    assert outcome(48.0, 50.0, 0.5, aero, VT) == 1
    assert outcome(55.0, 8.0, 0.5, aero, VT) == SUSTAINED


def test_period_two_looping_is_not_labelled_chaotic():
    aero = Aero(ld=LD)
    bottoms, _ = e12e.poincare_bottoms(make_rhs(6.0, 0.50, aero), 55.0, aero, tau_end=700.0, tau_trans=500.0)
    assert np.max(np.abs(bottoms[2:] - bottoms[:-2])) < 1e-3
    assert abs(bottoms[1] - bottoms[0]) > 5.0
    assert "POSITIVE" not in e12e._regime_label(0.002)
