"""Experiment 9: map of the number of loops, and the single curve drawn backwards from zero speed.

In the model with drag the initial velocity is w0 = (v_x0, v_y0) = v0 (cos θ0, sin θ0).
The velocity equations do not depend on x and y, so the number of loops depends only
on w0; the ground (y = 0) is ignored in this experiment.

The number of loops is the number of full anticlockwise turns of the velocity vector.
Each loop is counted once, when the velocity vector crosses the negative v_x half-axis
(θ = π, horizontal inverted flight) from above to below. At θ = π,
dθ/dt = g/v + (g/v_t^2) v > 0, so this axis cannot be crossed in the other direction.

Claim: the total turning angle of the velocity vector, Φ(w0) = θ(∞) - θ0, is
continuous everywhere except on the single trajectory (spiral) that is integrated
backwards from the point w = 0; across the spiral it jumps by exactly 2π. So all
physical boundaries where the number of loops changes lie on this spiral.

Reason: as long as the trajectory does not touch w = 0, θ(t) is well defined and
depends continuously on w0, so Φ is continuous too. A jump is possible only for
starts that later pass through w = 0. In the Cartesian form w = 0 is not singular
(there dw/dt = (0, -g)). Only one trajectory passes through it; its past is this
spiral.

Counting cut: the number of loops is n = (θ0 + Φ - γ) / 2π (θ0 ∈ (-π, π], γ is the
final glide angle). At θ0 = 180° (negative v_x half-axis, inverted start exactly at
the apex) θ0 jumps to -π, so n also jumps by 1. This is a counting rule: the motions
on the two sides of the cut are almost the same; only the answer to "is the loop at
whose apex the glider now is counted?" changes. Every integer-valued definition of a
loop has such a cut, because the region outside the spiral is in one piece.

The experiment makes three independent checks:
  1. Map: 401 x 401 grid, |w0| <= 100 m/s, vectorised RK4 (Δt = 0.01 s, 120 s).
     Compared with DOP853 with tight tolerances at 300 random points.
  2. Where two neighbouring pixels have different numbers of loops, the distance of
     the midpoint between them to the spiral is measured.
  3. On 24 rays (θ0 every 15 degrees) the boundaries are found by bisection with
     DOP853 to 1e-7 m/s and compared with the speeds at which the spiral crosses
     that ray.
"""

import math
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from common import FIGURES, GRID, INK, INK_2, SURFACE, plt, save, setup_style
from model import ASK21

G, V_T, LD = ASK21.g, ASK21.v_t, ASK21.ld_ratio
K = G / V_T**2

R_MAX = 100.0      # radius of the map (m/s)
N_GRID = 401       # pixel spacing 0.5 m/s
DT_MAP = 0.01      # RK4 step for the map (s)
T_END = 120.0      # in this region the last loop ends before 58 s (preliminary run)
RTOL = 1e-11       # tolerance of the DOP853 checks
N_RAYS = 24
BISECT_TOL = 1e-7  # interval at which bisection stops (m/s)
DATA = FIGURES / "exp9_data.npz"
SPIRAL = "#0b0b0b"  # the spiral and its crossings; distinct from the red of the map


def rhs(t, w):
    """Cartesian velocity equations, w = [v_x, v_y]; not singular at w = 0."""
    vx, vy = w
    kv = K * math.hypot(vx, vy)
    return [-kv * (vx / LD + vy), -G - kv * (vy / LD - vx)]


def _top(t, w):
    return w[1]


_top.direction = -1.0  # v_y from positive to negative


def loops_dop853(w0, rtol=RTOL):
    """Number of loops with DOP853 and tight tolerances. A start exactly at the apex (t = 0) is not a loop."""
    sol = solve_ivp(rhs, (0.0, T_END), list(w0), method="DOP853", rtol=rtol, atol=rtol, events=_top)
    t, ev = sol.t_events[0], sol.y_events[0]
    return int(np.sum((ev[:, 0] < 0.0) & (t > 0.0))) if len(ev) else 0


def loop_map():
    """Number of loops on the 401 x 401 grid (-1 outside the disc). Vectorised RK4."""
    axis = np.linspace(-R_MAX, R_MAX, N_GRID)
    vx0, vy0 = np.meshgrid(axis, axis)
    inside = np.hypot(vx0, vy0) <= R_MAX
    vx, vy = vx0[inside].copy(), vy0[inside].copy()
    count = np.zeros(vx.size, dtype=np.int16)

    def acc(vx, vy):
        kv = K * np.hypot(vx, vy)
        return -kv * (vx / LD + vy), -G - kv * (vy / LD - vx)

    h = DT_MAP
    for _ in range(int(round(T_END / h))):
        a1x, a1y = acc(vx, vy)
        a2x, a2y = acc(vx + 0.5 * h * a1x, vy + 0.5 * h * a1y)
        a3x, a3y = acc(vx + 0.5 * h * a2x, vy + 0.5 * h * a2y)
        a4x, a4y = acc(vx + h * a3x, vy + h * a3y)
        nx = vx + h / 6.0 * (a1x + 2 * a2x + 2 * a3x + a4x)
        ny = vy + h / 6.0 * (a1y + 2 * a2y + 2 * a3y + a4y)
        down = (vy > 0.0) & (ny <= 0.0)
        if down.any():
            s = vy[down] / (vy[down] - ny[down])
            x_cross = vx[down] + s * (nx[down] - vx[down])
            count[np.flatnonzero(down)[x_cross < 0.0]] += 1
        vx, vy = nx, ny

    grid = np.full(vx0.shape, -1, dtype=np.int16)
    grid[inside] = count
    return axis, grid


def spiral(r_stop):
    """Trajectory integrated backwards from w = 0 until |w| = r_stop."""
    def big(t, w):
        return math.hypot(*w) - r_stop

    big.terminal = True
    return solve_ivp(rhs, (0.0, -1e4), [0.0, 0.0], method="DOP853", rtol=1e-13, atol=1e-13,
                     events=big, dense_output=True)


def ray_crossings(sol, phi):
    """Speeds at which the spiral crosses the ray θ0 = phi (in increasing order)."""
    c, s = math.cos(phi), math.sin(phi)
    t = np.linspace(sol.t[0], sol.t[-1], 400001)
    vx, vy = sol.sol(t)
    side = vx * s - vy * c
    speeds = []
    for i in np.flatnonzero(side[:-1] * side[1:] < 0.0):
        if vx[i] * c + vy[i] * s <= 0.0:
            continue
        tc = brentq(lambda tt: (lambda w: w[0] * s - w[1] * c)(sol.sol(tt)), t[i], t[i + 1], xtol=1e-15)
        speeds.append(float(np.hypot(*sol.sol(tc))))
    return sorted(speeds)


def ray_boundaries(phi):
    """Speeds on the ray θ0 = phi where the number of loops changes (DOP853, bisection)."""
    c, s = math.cos(phi), math.sin(phi)
    radii = np.arange(0.5, R_MAX + 1e-9, 0.5)
    counts = [loops_dop853((r * c, r * s)) for r in radii]
    found = []
    for i in range(len(radii) - 1):
        if counts[i] == counts[i + 1]:
            continue
        lo, hi, n_lo = radii[i], radii[i + 1], counts[i]
        while hi - lo > BISECT_TOL:
            mid = 0.5 * (lo + hi)
            if loops_dop853((mid * c, mid * s)) == n_lo:
                lo = mid
            else:
                hi = mid
        found.append((0.5 * (lo + hi), counts[i], counts[i + 1]))
    return found


def compute():
    t0 = time.time()
    print("1) Map (vectorised RK4) ...", flush=True)
    axis, grid = loop_map()
    print(f"   {time.time() - t0:.0f} s, number of loops {grid[grid >= 0].min()}..{grid.max()}", flush=True)

    rng = np.random.default_rng(9)
    inside = np.argwhere(grid >= 0)
    picks = inside[rng.choice(len(inside), 300, replace=False)]
    agree = sum(loops_dop853((axis[j], axis[i])) == grid[i, j] for i, j in picks)
    print(f"   300 random pixels with DOP853: {agree}/300 equal", flush=True)

    print("2) Spiral (backwards from w = 0) ...", flush=True)
    sp = spiral(R_MAX * 1.1)
    ts = np.linspace(sp.t[0], sp.t[-1], 400001)
    curve = sp.sol(ts).T

    print("3) Rays (DOP853 + bisection) ...", flush=True)
    rays = []
    for m in range(N_RAYS):
        phi = math.radians(-180.0 + 15.0 * m)
        found = ray_boundaries(phi)
        cross = [v for v in ray_crossings(sp, phi) if v <= R_MAX]
        rays.append((phi, found, cross))
        print(f"   θ0 = {math.degrees(phi):6.0f}°: {len(found)} boundaries, the spiral crosses {len(cross)} times", flush=True)

    big = spiral(1000.0)
    far = [v for v in ray_crossings(big, 0.0)]
    np.savez(DATA, axis=axis, grid=grid, curve=curve, agree=agree, far=np.array(far),
             rays=np.array([(p, v, a, b) for p, f, _ in rays for v, a, b in f]),
             cross=np.array([(p, v) for p, _, c in rays for v in c]))
    print(f"   total {time.time() - t0:.0f} s, data: figures/{DATA.name}")


def report(d):
    axis, grid, curve = d["axis"], d["grid"], d["curve"]
    h = axis[1] - axis[0]
    print(f"\nMap: {N_GRID} x {N_GRID}, pixel {h} m/s, |w0| <= {R_MAX} m/s")
    print(f"  300 random pixels with DOP853: {int(d['agree'])}/300 equal")

    tree = cKDTree(curve)
    dists, jumps, n_seam = [], [], 0
    for horizontal in (True, False):
        a = grid[:, :-1] if horizontal else grid[:-1, :]
        b = grid[:, 1:] if horizontal else grid[1:, :]
        ii, jj = np.nonzero((a >= 0) & (b >= 0) & (a != b))
        jumps.extend(np.abs(a[ii, jj] - b[ii, jj]).tolist())
        mx = axis[jj] + (0.5 * h if horizontal else 0.0)
        my = axis[ii] + (0.0 if horizontal else 0.5 * h)
        # Counting cut: negative v_x half-axis (θ0 = 180°, start exactly at the apex).
        seam = np.zeros(len(ii), bool) if horizontal else (axis[ii] <= 0.0) & (axis[ii] + h > 0.0) & (mx < 0.0)
        n_seam += int(seam.sum())
        dists.extend(tree.query(np.column_stack([mx[~seam], my[~seam]]))[0].tolist())
    dists = np.array(dists)
    print(f"  Between neighbouring pixels: {len(jumps)} boundaries; difference in the number of loops always 1: "
          f"{set(jumps) == {1}} (differences: {sorted(set(jumps))})")
    print(f"  Of these, {n_seam} are on the counting cut θ0 = 180° (negative v_x half-axis)")
    print(f"  Remaining {len(dists)} boundaries, distance of the midpoint to the spiral: at most {dists.max():.3f} m/s "
          f"(half of the pixel diagonal {0.5 * h * math.sqrt(2):.3f} m/s), mean {dists.mean():.3f} m/s")

    rays, cross = d["rays"], d["cross"]
    worst, n_match, n_total = 0.0, 0, 0
    for phi in np.unique(np.concatenate([rays[:, 0], cross[:, 0]])):
        found = np.sort(rays[rays[:, 0] == phi, 1])
        spiral_v = np.sort(cross[np.isclose(cross[:, 0], phi), 1])
        n_total += 1
        if len(found) == len(spiral_v):
            n_match += 1
            if len(found):
                worst = max(worst, float(np.max(np.abs(found - spiral_v))))
    print(f"\n{N_RAYS} rays: rays where the number of boundaries equals the number of crossings of the spiral {n_match}/{n_total}")
    print(f"  Largest difference between a boundary found by bisection and the spiral: {worst:.1e} m/s "
          f"(bisection interval {BISECT_TOL:.0e})")
    up = rays[rays[:, 3] - rays[:, 2] == 1]  # columns: θ0, v0, count inside, count outside
    print(f"  At every boundary the number of loops increases by 1 as v0 increases: {len(up) == len(rays)}")

    far = d["far"]
    print("\nBoundaries on the ray θ0 = 0 and successive ratios (from the spiral, up to 1000 m/s):")
    print("  " + ", ".join(f"{v:.2f}" for v in far[:12]))
    ratios = far[1:] / far[:-1]
    print("  ratio: " + ", ".join(f"{r:.4f}" for r in ratios[:12]) + f", ..., last {ratios[-1]:.4f}")
    print(f"  e^(2π/(L/D)) = {math.exp(2 * math.pi / LD):.4f}")


def plot(d):
    from matplotlib import patheffects
    from matplotlib.colors import BoundaryNorm, ListedColormap

    axis, grid, curve = d["axis"], d["grid"], d["curve"]
    n_max = int(grid.max())
    # One hue, from light to dark (red).
    reds = ["#fbeae8", "#f7d9d5", "#f2c5bf", "#ecafa8", "#e5978f", "#dd7f77", "#d3665f",
            "#c84e49", "#ba3735", "#a82426", "#94171b", "#7d0e13", "#65080d"]
    ramp = [reds[round(i * (len(reds) - 1) / max(n_max, 1))] for i in range(n_max + 1)]
    cmap = ListedColormap(ramp)
    cmap.set_bad(SURFACE)
    norm = BoundaryNorm(np.arange(-0.5, n_max + 1.5), cmap.N)
    halo = [patheffects.withStroke(linewidth=3.2, foreground="white")]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 5.0), gridspec_kw={"width_ratios": [1.05, 1.0]})
    shown = np.ma.masked_less(grid, 0)
    im = ax.imshow(shown, origin="lower", extent=[axis[0], axis[-1], axis[0], axis[-1]],
                   cmap=cmap, norm=norm, interpolation="nearest")
    ax.plot([-R_MAX, 0.0], [0.0, 0.0], color="white", linewidth=1.3, linestyle=(0, (3, 2)))
    ax.annotate("counting cut\n$\\theta_0$ = 180°", (-78, 0), xytext=(-99, 84), color=INK_2, fontsize=8,
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.7})
    out = np.flatnonzero(np.hypot(curve[:, 0], curve[:, 1]) > R_MAX)
    shown_curve = curve[: out[0]] if len(out) else curve
    ax.plot(shown_curve[:, 0], shown_curve[:, 1], color=SPIRAL, linewidth=1.4, path_effects=halo)
    ax.plot([0], [0], "o", color=SPIRAL, markersize=5, markeredgecolor="white", markeredgewidth=1.2)
    ax.annotate("w = 0\n(zero speed)", (0, 0), xytext=(12, -32), textcoords="offset points",
                color=INK, fontsize=8, arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.7})
    ax.set_xlim(-R_MAX, R_MAX)
    ax.set_ylim(-R_MAX, R_MAX)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set(xlabel="Initial $v_{x,0}$ (m/s)", ylabel="Initial $v_{y,0}$ (m/s)")
    ax.set_title("The loop boundaries lie on a single spiral")
    cb = fig.colorbar(im, ax=ax, ticks=range(n_max + 1), fraction=0.046, pad=0.03)
    cb.set_label("Number of loops", color=INK_2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0)

    rays = d["rays"]
    zero = np.sort(rays[np.isclose(rays[:, 0], 0.0), 1])
    v = np.linspace(0.5, R_MAX, 2000)
    n = np.searchsorted(zero, v)
    bx.step(v, n, where="post", color=INK, linewidth=1.6)
    for b in zero:
        bx.axvline(b, color=GRID, linewidth=1.0, zorder=0)
    cross = d["cross"]
    on_ray = np.sort(cross[np.isclose(cross[:, 0], 0.0), 1])
    bx.plot(on_ray, np.arange(len(on_ray)) + 0.5, "o", color=SPIRAL, markersize=6,
            label="Speed where the spiral crosses the ray $\\theta_0$ = 0")
    bx.set(xlabel="Initial speed $v_0$ (m/s), $\\theta_0$ = 0", ylabel="Number of loops")
    bx.set_title("Staircase for a horizontal start")
    bx.set_xlim(0, R_MAX)
    bx.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "exp9_loop_map.png")


def main():
    setup_style()
    print("Experiment 9: map of the number of loops and the spiral drawn backwards from w = 0")
    if "--recompute" in sys.argv or not DATA.exists():
        compute()
    d = np.load(DATA)
    report(d)
    plot(d)


if __name__ == "__main__":
    main()
