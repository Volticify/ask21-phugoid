"""Common parts of the experiments: initial condition, reference solution, plot style."""

import math
import sys
import warnings
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from model import ASK21, LowSpeedWarning, f, phugoid_period

# The experiments go to low speed on purpose; results are measured, not warned about.
warnings.simplefilter("ignore", LowSpeedWarning)

FIGURES = ROOT / "figures"
V_T = ASK21.v_t
G = ASK21.g
T_THEORY = phugoid_period(V_T)
Y0 = 1000.0

rhs_no_drag = partial(f, drag=False)
rhs_drag = partial(f, drag=True)

# Colour and marker belong to the method; they are the same in every plot.
STYLE = {
    "Euler": {"color": "#8f8f8f", "marker": "o"},
    "Modified Euler": {"color": "#e08a1e", "marker": "s"},
    "RK4": {"color": "#b3151b", "marker": "^"},
    "ABM4": {"color": "#c9a227", "marker": "D"},
    "Trapezoidal": {"color": "#c98bb0", "marker": "v"},
    "RKF45": {"color": "#3d7a4b", "marker": "P"},
}
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "lines.linewidth": 2,
        "lines.markersize": 6,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
    })


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: figures/{name}")


def initial_state(amplitude):
    """State that starts at theta = 0 with v = v_t (1 + amplitude)."""
    return np.array([V_T * (1.0 + amplitude), 0.0, 0.0, Y0])


def reference(rhs, u0, t_end, tol=1e-12):
    """DOP853 solution with tight tolerances; the errors of the methods are measured against it."""
    return solve_ivp(rhs, (0.0, t_end), u0, method="DOP853", rtol=tol, atol=tol, dense_output=True)


def theta_up_crossings(t, theta):
    """Times when theta goes from negative to positive (linear interpolation)."""
    idx = np.where((theta[:-1] < 0.0) & (theta[1:] >= 0.0))[0]
    return t[idx] - theta[idx] * (t[idx + 1] - t[idx]) / (theta[idx + 1] - theta[idx])


def measured_period(t, theta):
    """Mean interval between successive upward crossings; nan if there are too few."""
    crossings = theta_up_crossings(t, theta)
    if len(crossings) < 2:
        return math.nan
    return (crossings[-1] - crossings[0]) / (len(crossings) - 1)


def reference_period(rhs, u0, n_periods=4):
    """Reference period from event detection."""
    def crossing(t, u):
        return u[1]

    crossing.direction = 1.0
    sol = solve_ivp(rhs, (0.0, (n_periods + 2) * 6.0 * T_THEORY), u0, method="DOP853",
                    rtol=1e-12, atol=1e-12, events=crossing)
    times = sol.t_events[0]
    return (times[-1] - times[0]) / (len(times) - 1)
