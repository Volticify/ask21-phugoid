"""MAT423E ASK 21 phugoid project: runs all experiments (Experiments 1–14).

Usage:
  python experiments/run_all.py --quick        # Fast core experiments (1, 3–8, 13, 14)
  python experiments/run_all.py --all          # All experiments (Experiments 1–14)
  python experiments/run_all.py --only exp13 exp14
  python experiments/run_all.py --verify       # Fast numerical check without the heavy plots
  python experiments/run_all.py --list         # List all registered experiments
"""

import argparse
import importlib
import math
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

CORE_EXPERIMENTS = [
    ("exp1", "exp1_convergence", "Experiments 1–2: order of convergence and cost"),
    ("exp3", "exp3_invariants", "Experiment 3: conservation of energy and K over 100 periods"),
    ("exp4", "exp4_amplitude_drag", "Experiments 4a–4b: amplitude and period, damping by drag"),
    ("exp5", "exp5_singularity", "Experiment 5: v = 0 singularity and adaptive step"),
    ("exp6", "exp6_nave_ross", "Experiment 6: Nave–Ross comparison and Cartesian form"),
    ("exp7", "exp7_separatrix", "Experiment 7: resolution of the separatrix K = 0"),
    ("exp8", "exp8_geometric", "Experiment 8: midpoint and projection methods"),
    ("exp13", "exp13_shooting", "Experiment 13: shooting method in the Barba model"),
    ("exp14", "exp14_pitch_shooting", "Experiment 14: shooting method in the pitch model"),
]

EXTENDED_EXPERIMENTS = [
    ("exp9", "exp9_loop_map", "Experiment 9: single-spiral map of the number of loops (slow)"),
    ("exp9b", "exp9b_drag_free_limit", "Experiment 9b: drag-free limit L/D -> ∞"),
    ("exp9c", "exp9c_stall_bands", "Experiment 9c: stall bands"),
    ("exp9c_intervals", "exp9c_apex_intervals", "Experiment 9c (extra): apex speed scan inside the intervals"),
    ("exp9c_constant", "exp9c_apex_constant", "Experiment 9c (extra): the constant v* for different L/D"),
    ("exp10", "exp10_methods_at_boundary", "Experiment 10: C^{1,1} order reduction near the boundary"),
    ("exp10b", "exp10b_sundman", "Experiment 10b: polar form with Sundman time"),
    ("exp11", "exp11_c_derivation", "Experiment 11: lemniscate constant and derivation of c₁"),
    ("exp11b", "exp11b_second_order", "Experiment 11b: second-order correction for all n"),
    ("exp11c", "exp11c_boundary_law", "Experiment 11c: high-speed exponential law and N(v₀)"),
    ("exp12", "exp12_pitch_dynamics", "Experiment 12: pitch dynamics map (slow)"),
    ("exp12b", "exp12b_sustained_looping", "Experiment 12b: region of sustained looping"),
    ("exp12c", "exp12c_real_glider", "Experiment 12c: comparison with the PW-5"),
    ("exp12d", "exp12d_shift_coefficient", "Experiment 12d: closed-form shift coefficient A/Ω"),
    ("exp12e", "exp12e_chaotic_looping", "Experiment 12e: Poincaré return map and Lyapunov exponent"),
]

ALL_EXPERIMENTS = CORE_EXPERIMENTS + EXTENDED_EXPERIMENTS
BY_KEY = {k: (mod, desc) for k, mod, desc in ALL_EXPERIMENTS}


def run_verify():
    """Quickly checks the main numerical results (no plots)."""
    import exp11b_second_order as e11b
    import exp12e_chaotic_looping as e12e
    import exp13_shooting as e13
    import exp14_pitch_shooting as e14
    from model_pitch import Aero, make_rhs

    checks = []

    def check(name, ok, detail):
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}: {detail}")

    print("=== Fast numerical check (Experiments 9–14) ===")
    vt = 25.0
    eps = 1.0 / 34.0
    c1 = (math.sqrt(3.0) / 2.0) * e11b.VARPI * vt
    check("c₁ = (√3/2)·ϖ·v_t", abs(c1 - 56.769) < 0.002, f"{c1:.4f} m/s (expected ≈ 56.769)")

    bnds = e11b.boundaries_(eps, 11) * vt
    check("ASK 21 v_{b,1}", abs(bnds[0] - 44.9883) < 0.001, f"{bnds[0]:.6f} m/s")
    check("ASK 21 v_{b,2}", abs(bnds[1] - 49.0632) < 0.001, f"{bnds[1]:.6f} m/s")
    check("ASK 21 v_{b,3}", abs(bnds[2] - 54.1884) < 0.001, f"{bnds[2]:.6f} m/s")

    v1_app = vt * (math.sqrt(3.0) + eps * e11b.a(1))
    v2_app = v1_app + vt * (eps ** 2) * e11b.b(1)
    check("1st-order error (n=1)", abs(v1_app - bnds[0]) < 0.02, f"|error| = {abs(v1_app - bnds[0]):.4f} m/s")
    check("2nd-order error (n=1)", abs(v2_app - bnds[0]) < 0.002, f"|error| = {abs(v2_app - bnds[0]):.4f} m/s")

    z = bnds / vt
    exps = [
        math.log((z[k + 1] ** 2 - 2.0) / (z[k] ** 2 - 2.0)) / (4.0 * math.pi * eps)
        for k in range(2, 10)
    ]
    max_dev = max(abs(x - 1.0) for x in exps)
    exp_ratio = math.exp(4.0 * math.pi / 34.0)
    check(
        "High-speed exponent law (n=3..10)",
        max_dev < 0.01,
        f"min={min(exps):.5f}, max={max(exps):.5f}, max|deviation|={max_dev:.5f} (e^4πε={exp_ratio:.5f})",
    )

    e13.COUNTER["nfev"] = 0
    z1 = math.sqrt(3.0) + eps * e11b.a(1)
    path13 = e13.secant(1, z1, z1 + 0.05 / vt)  # stops by its own rule, without the reference value
    err13 = abs(path13[-1] * vt - bnds[0])
    check("Experiment 13 secant (n=1)", err13 < 1e-10 and (len(path13) + 2) <= 7,
          f"{len(path13)+2} integrations, |v - v_ref| = {err13:.2e} m/s")

    aero = Aero(ld=34.0)
    rhs50 = make_rhs(50.0, 0.5, aero)
    v_ref50 = e14.reference_boundary(50.0, aero, rhs50)
    v_init50 = e14.V_B_INF + e14.A_CLOSED / 50.0
    v14_50, path50 = e14.secant(v_init50, v_init50 + 0.05, 50.0, aero, rhs50)
    check(
        "Experiment 14 pitch shooting (Ω=50, DOP853)",
        abs(v14_50 - 47.73879308) < 1e-6 and abs(v14_50 - v_ref50) < 1e-8 and (len(path50) + 2) <= 10,
        f"v_b(50)={v14_50:.8f} m/s, {len(path50)+2} integrations, |v-v_ref|={abs(v14_50-v_ref50):.2e}",
    )

    rhs100 = make_rhs(100.0, 0.5, aero)
    v_ref100 = e14.reference_boundary(100.0, aero, rhs100)
    v_init100 = e14.V_B_INF + e14.A_CLOSED / 100.0
    v14_100, path100 = e14.secant(v_init100, v_init100 + 0.05, 100.0, aero, rhs100, method="Radau", rtol=1e-10, atol=1e-12)
    check(
        "Experiment 14 pitch shooting (Ω=100, Radau)",
        abs(v14_100 - 46.38868784) < 1e-6 and abs(v14_100 - v_ref100) < 1e-7 and (len(path100) + 2) <= 10,
        f"v_b(100)={v14_100:.8f} m/s, {len(path100)+2} integrations, |v-v_ref|={abs(v14_100-v_ref100):.2e}",
    )

    v100_dop, _ = e14.secant(v_init100, v_init100 + 0.05, 100.0, aero, rhs100, method="DOP853", rtol=1e-10, atol=1e-12)
    check(
        "Experiment 14 Ω=100 Radau↔DOP853 cross-check",
        abs(v14_100 - v100_dop) < 1e-7,
        f"|Radau-DOP853| = {abs(v14_100 - v100_dop):.2e} m/s",
    )

    rhs8 = make_rhs(8.0, 0.50, aero)
    _, lam_tumble_s, _, _ = e12e.benettin_lyapunov(rhs8, 55.0, aero, tau_trans=120.0, dt=2.0, n_steps=80)
    _, lam_glide_s, _, _ = e12e.benettin_lyapunov(rhs8, 30.0, aero, tau_trans=120.0, dt=2.0, n_steps=60)
    check(
        "Experiment 12e finite-time exponent (Ω=8: looping > 0, glide < 0)",
        lam_tumble_s > 0.005 and lam_glide_s < 0.0,
        f"looping λ₁={lam_tumble_s:+.5f} s⁻¹, glide λ₁={lam_glide_s:+.5f} s⁻¹",
    )

    failed = [c for c in checks if not c[1]]
    print(f"\nTotal: {len(checks) - len(failed)}/{len(checks)} passed.")
    return 0 if not failed else 1


def run_selected(items):
    for key, mod_name, desc in items:
        print("=" * 72)
        print(f"▶ {desc}  [{key}: {mod_name}.py]")
        t0 = time.perf_counter()
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, "main"):
            raise RuntimeError(f"{mod_name}.py has no main() function.")
        mod.main()
        print(f"  ⏱ Time: {time.perf_counter() - t0:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Runs the MAT423E ASK 21 phugoid experiments")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="Run all of Experiments 1–14")
    grp.add_argument("--quick", action="store_true", help="Run the fast core experiments (default)")
    grp.add_argument("--only", nargs="+", metavar="EXPERIMENT", help="Run selected experiments (e.g. exp13 exp14)")
    grp.add_argument("--verify", action="store_true", help="Run the fast numerical check")
    grp.add_argument("--list", action="store_true", help="List the registered experiments")
    ap.add_argument("--force", action="store_true", help="Delete the cache files (exp9/12_data.npz) and compute again")
    args = ap.parse_args()

    if args.list:
        print("Core experiments (--quick):")
        for k, m, d in CORE_EXPERIMENTS:
            print(f"  {k:7s}  {m:28s}  {d}")
        print("\nExtended experiments (--all):")
        for k, m, d in EXTENDED_EXPERIMENTS:
            print(f"  {k:7s}  {m:28s}  {d}")
        return 0

    if args.verify:
        return run_verify()

    def maybe_clear_caches(items):
        if not args.force:
            return
        fig_dir = EXP_DIR.parent / "figures"
        keys = {k for k, _, _ in items}
        if "exp9" in keys:
            p = fig_dir / "exp9_data.npz"
            if p.exists():
                p.unlink()
                print(f"  [force] Cache deleted: {p.name}")
        if "exp12" in keys:
            p = fig_dir / "exp12_data.npz"
            if p.exists():
                p.unlink()
                print(f"  [force] Cache deleted: {p.name}")

    if args.only:
        chosen = []
        for k in args.only:
            if k not in BY_KEY:
                print(f"Unknown experiment key: {k}. Use --list to see the list.")
                return 2
            m, d = BY_KEY[k]
            chosen.append((k, m, d))
        maybe_clear_caches(chosen)
        run_selected(chosen)
        return 0

    if args.all:
        maybe_clear_caches(ALL_EXPERIMENTS)
        run_selected(ALL_EXPERIMENTS)
        return 0

    run_selected(CORE_EXPERIMENTS)
    print("\nNote: use --all or --only for the extended experiments (exp9–exp12e).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
