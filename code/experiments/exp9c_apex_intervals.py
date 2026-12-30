"""Experiment 9c (continued): largest value v* of the minimum apex speed in each interval between boundaries (L/D = 34, v0 = 30–200 m/s). Output: figures/exp9c_apex_output.txt."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

VT, G, EPS = 25.0, 9.81, 1 / 34
TU = VT / G

def f(t, w):
    x, y = w; r = np.hypot(x, y)
    return [-r * (y + EPS * x), -1.0 + r * (x - EPS * y)]

def apex(t, w): return w[1]
apex.direction = -1

def vmin(v0, T=150):
    s = solve_ivp(f, (0, T / TU), [v0 / VT, 0.0], method="DOP853", rtol=1e-11, atol=1e-13, events=apex)
    ev = s.y_events[0]
    return VT * min(np.hypot(*e) for e in ev)

def main():
    v = np.arange(30.0, 200.0001, 0.2)
    m = np.array([vmin(x) for x in v])
    local_ = [i for i in range(1, len(v) - 1) if m[i] >= m[i - 1] and m[i] >= m[i + 1] and v[i] > 44]
    print("number of local peaks on the coarse grid:", len(local_))
    for i in local_:
        r = minimize_scalar(lambda x: -vmin(x), bounds=(v[i] - 0.2, v[i] + 0.2), method="bounded", options={"xatol": 1e-5})
        print(f"  v0 = {r.x:8.3f} m/s   largest v_min = {-r.fun:.4f} m/s")


if __name__ == "__main__":
    main()
