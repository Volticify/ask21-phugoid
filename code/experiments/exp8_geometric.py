"""Experiment 8: methods that conserve by construction (no drag, 100 periods).

Same conditions as Experiment 3 (A = 0.2, dt = 0.05 s). Methods added:
- Implicit midpoint: E = v^2/2 + g y is quadratic, so it should be conserved exactly;
  K = v cos(theta) - v^3/(3 v_t^2) is not quadratic, so it is expected to drift.
- Projection: after every step the solution is pulled back to the surface {E = E0, K = K0}.

To show that conservation does not mean accuracy, the error of the final state (phase
error) is also measured against the DOP853 reference.
"""

import math

import numpy as np

from common import STYLE, T_THEORY, V_T, initial_state, plt, reference, rhs_no_drag, save, setup_style
from methods import euler, implicit_midpoint, projected, rk4, trapezoid
from model import energy, invariant_k, invariants_polar

AMPLITUDE = 0.2
N_PERIODS = 100
DT = 0.05

METHODS = {
    "Trapezoidal": trapezoid,
    "Midpoint": implicit_midpoint,
    "RK4": rk4,
    "RK4 + projection": projected("RK4", invariants_polar),
    "Euler": euler,
    "Euler + projection": projected("Euler", invariants_polar),
}
EXTRA_STYLE = {
    "Midpoint": {"color": "#7a5c9e", "marker": "X"},
    "RK4 + projection": {"color": "#0b0b0b", "marker": "*"},
    "Euler + projection": {"color": "#8f8f8f", "marker": "o", "linestyle": "--", "markerfacecolor": "none"},
}


def style(name):
    return EXTRA_STYLE.get(name) or STYLE[name]


def main():
    setup_style()
    u0 = initial_state(AMPLITUDE)
    t_end = N_PERIODS * T_THEORY
    e0, k0 = energy(u0), invariant_k(u0)
    e_scale = V_T**2 / 2.0
    ref = reference(rhs_no_drag, u0, t_end)
    u_ref = ref.sol(t_end)

    print(f"Experiment 8: A = {AMPLITUDE}, {N_PERIODS} periods ({t_end:.0f} s), dt = {DT} s")
    print(f"{'method':<21}{'status':<8}{'max|dE|/(v_t^2/2)':>19}{'max|dK/K0|':>13}"
          f"{'end |dv|/v_t':>16}{'end |dtheta|':>18}{'f calls':>11}")
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)
    for name, method in METHODS.items():
        sol = method(rhs_no_drag, (0.0, t_end), u0, DT)
        de = np.abs(energy(sol.u) - e0) / e_scale
        dk = np.abs(invariant_k(sol.u) - k0) / abs(k0)
        dv = abs(sol.u[-1, 0] - u_ref[0]) / V_T
        dtheta = abs(math.remainder(sol.u[-1, 1] - u_ref[1], 2.0 * math.pi))
        print(f"{name:<21}{sol.status:<8}{de.max():>19.2e}{dk.max():>13.2e}{dv:>16.2e}{dtheta:>18.2e}{sol.nfev:>11}")
        stride = max(1, len(sol.t) // 800)
        s = dict(style(name), markevery=max(1, len(sol.t[::stride]) // 8))
        # Floor of 1e-16 so that an exactly conserved quantity is visible on the log axis.
        axes[0].semilogy(sol.t[1::stride], np.maximum(np.maximum.accumulate(de[1:]), 1e-16)[::stride], label=name, **s)
        axes[1].semilogy(sol.t[1::stride], np.maximum(np.maximum.accumulate(dk[1:]), 1e-16)[::stride], label=name, **s)
    axes[0].set_ylabel("Maximum |ΔE| / ($v_t^2/2$)")
    axes[1].set_ylabel("Maximum |ΔK / $K_0$|")
    axes[1].set_xlabel("Time (s)")
    axes[0].set_title("Midpoint conserves E, projection E and K, to round-off level")
    axes[1].legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=9)
    fig.tight_layout()
    save(fig, "exp8_geometric.png")


if __name__ == "__main__":
    main()
