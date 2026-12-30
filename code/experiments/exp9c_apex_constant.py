"""Experiment 9c (continued): test of the estimate v* ≈ ε·I·v_t = √3·ϖ·v_t/(L/D) for different L/D. Output: figures/exp9c_apex_output.txt."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

VT, G = 25.0, 9.81
I = 4.541535  # √3·ϖ

def vstar(LD):
    eps = 1 / LD
    def f(t, w):
        x, y = w; r = np.hypot(x, y)
        return [-r * (y + eps * x), -1.0 + r * (x - eps * y)]
    def apex(t, w): return w[1]
    apex.direction = -1
    def vmin(z0):
        s = solve_ivp(f, (0, 60.0), [z0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14, events=apex)
        return min(np.hypot(*e) for e in s.y_events[0])
    z = np.sqrt(3) + np.linspace(0.02, 4.5, 260) * eps * I
    m = np.array([vmin(x) for x in z])
    i = next(k for k in range(1, len(z) - 1) if m[k] >= m[k - 1] and m[k] >= m[k + 1] and m[k] > 0.3 * eps * I)
    h = z[1] - z[0]
    r = minimize_scalar(lambda x: -vmin(x), bounds=(z[i] - h, z[i] + h), method="bounded", options={"xatol": 1e-9})
    return -r.fun, r.x

def main():
    print(" L/D    v* (m/s)   1st order εIv_t    ratio    κ = (v*/v_t − Iε)/ε²")
    for LD in [15, 25, 34, 50, 100, 200, 400]:
        w, z = vstar(LD)
        eps = 1 / LD
        print(f"{LD:4d}  {VT * w:9.5f}   {VT * I * eps:9.5f}         {w / (I * eps):.5f}   {(w - I * eps) / eps**2:8.4f}")


if __name__ == "__main__":
    main()
