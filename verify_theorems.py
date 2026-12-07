# MATH 685 Final Project: numerical checks of the four theorems on slides 6 and 7.
# Run from this folder:   python verify_theorems.py
# Saves theorem_checks.txt.  Random parameters come from a fixed seed, so the run is repeatable.
#
# Model:  D C'' - v C' - R(C) = 0,  C(0) = C(L) = C0,  R(C) = k C + Vmax C / (Km + C).
#
# Theorem 1  There is exactly one solution, and 0 < C(x) < C0 inside the tissue.
# Theorem 2  More uptake means less oxygen everywhere.  So C_MM < C_combined < C_linear (matched
#            at C0), and C_min falls with L, k, Vmax and rises with Km (and with D when v = 0).
# Theorem 3  With v = 0, R0 = R(C0), lam = sqrt(R0 / (D C0)):
#            C0 - R0 x (L-x) / (2D)  <=  C(x)  <=  C0 cosh(lam (x - L/2)) / cosh(lam L/2),
#            and the largest safe spacing satisfies
#            sqrt(8 D (C0 - C*) / R0)  <=  L_max  <=  (2 / lam) arccosh(C0 / C*).
# Theorem 4  If h |v| / (2D) <= 1, the finite-difference solution satisfies 0 < C_i < C0 and
#            max |C_i - C(x_i)| <= h^2 (D M4 + 2 |v| M3) / (12 R'(C0)).

import math
import os
import time
import numpy as np
from scipy.integrate import solve_bvp

import bvp

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(685)
TOL = 1e-7          # slack for rounding and the O(h^2) grid error when comparing two solutions
N = 800
lines = []


def report(text=""):
    print(text)
    lines.append(text)


def R(C, m):
    return m["k"] * C + m["Vmax"] * C / (m["Km"] + C)


def R1(C, m):
    return m["k"] + m["Vmax"] * m["Km"] / (m["Km"] + C) ** 2


def R2(C, m):
    return -2 * m["Vmax"] * m["Km"] / (m["Km"] + C) ** 3


def random_model(flow=True):
    """Random parameters over wide ranges.  About a quarter of the draws are pure linear
    and a quarter pure Michaelis-Menten."""
    kind = rng.integers(4)
    C0 = float(rng.uniform(10, 100))
    D = float(10 ** rng.uniform(math.log10(300), math.log10(5000)))
    L = float(rng.uniform(20, 300))
    Km = float(10 ** rng.uniform(-0.7, 1.3))
    k = 0.0 if kind == 0 else float(10 ** rng.uniform(-2, 0.3))
    Vmax = 0.0 if kind == 1 else float(rng.uniform(1, 50))
    Pe = float(rng.uniform(-8, 8)) if flow else 0.0
    return dict(D=D, v=Pe * D / L, k=k, Vmax=Vmax, Km=Km, C0=C0), L


def solve(L, m, n=N):
    """Plain Newton from C = 0, the iteration that Theorem 4(c) guarantees."""
    x, C, info = bvp.solve_fd(L, N=n, maxit=600, damped=False, start="zero", **m)
    if not info["converged"]:
        raise RuntimeError("Newton from C = 0 did not converge")
    return x, C


def newton_path(L, m, n):
    """Newton from C = 0 again, this time watching every iterate.
    Returns the number of iterations and the largest downward move of any grid value."""
    h = L / n
    lo, ce, up = bvp.fd_coefficients(h, m["D"], m["v"])
    b = np.zeros(n - 1)
    b[0], b[-1] = lo * m["C0"], up * m["C0"]
    lower, upper = np.full(n - 2, lo), np.full(n - 2, up)

    def F(C):
        out = ce * C - bvp.uptake(C, m["k"], m["Vmax"], m["Km"]) + b
        out[1:] += lo * C[:-1]
        out[:-1] += up * C[1:]
        return out

    C = np.zeros(n - 1)
    worst_drop = 0.0
    for it in range(1, 601):
        dC = bvp.thomas(lower, ce - bvp.uptake_slope(C, m["k"], m["Vmax"], m["Km"]), upper, -F(C))
        worst_drop = max(worst_drop, -dC.min() / m["C0"])
        C = C + dC
        if np.max(np.abs(dC)) < 1e-10 * m["C0"]:
            return it, worst_drop
    raise RuntimeError("Newton from C = 0 did not converge")


def cmin(L, m, n=N):
    x, C = solve(L, m, n)
    return bvp.minimum(x, C)[1]


t0 = time.time()
TRIALS = 400

# ---------------------------------------------------------------- Theorem 1
worst_low, worst_high, bad = np.inf, -np.inf, 0
for _ in range(TRIALS):
    m, L = random_model()
    x, C = solve(L, m)
    inner = C[1:-1]
    worst_low = min(worst_low, inner.min() / m["C0"])
    worst_high = max(worst_high, inner.max() / m["C0"])
    # a true value can be below machine precision deep in starving tissue, hence the -1e-14
    bad += int(inner.min() < -1e-14 * m["C0"] or inner.max() >= m["C0"])
report("Theorem 1, bounds: %d random models, violations of 0 < C < C0: %d" % (TRIALS, bad))
report("    smallest C/C0 seen %.3e, largest interior C/C0 seen %.6f" % (worst_low, worst_high))

# Uniqueness: an independent solver (scipy solve_bvp) from three very different starting guesses.
diffs = []
for _ in range(25):
    m, L = random_model()
    x, C = solve(L, m, 1600)

    def rhs(t, y):
        c = np.maximum(y[0], 0.0)
        return np.vstack([y[1], (m["v"] * y[1] + m["k"] * c + m["Vmax"] * c / (m["Km"] + c)) / m["D"]])

    def bc(a, b):
        return np.array([a[0] - m["C0"], b[0] - m["C0"]])

    t = np.linspace(0, L, 200)
    for guess in (m["C0"] * np.ones_like(t), 0.05 * m["C0"] * np.ones_like(t),
                  m["C0"] * (1 + np.sin(np.pi * t / L))):
        s = solve_bvp(rhs, bc, t, np.vstack([guess, np.zeros_like(t)]), tol=1e-7, max_nodes=200000)
        if s.success:
            diffs.append(np.max(np.abs(s.sol(x)[0] - C)) / m["C0"])
report("Theorem 1, uniqueness: %d solves by scipy from 3 different guesses; largest relative"
       " difference from FD = %.1e" % (len(diffs), max(diffs)))

# ---------------------------------------------------------------- Theorem 2
order_bad = 0
for _ in range(TRIALS // 2):
    m, L = random_model()
    k_match = m["Vmax"] / (m["Km"] + m["C0"]) if m["Vmax"] > 0 else m["k"]
    Vmax = m["Vmax"] if m["Vmax"] > 0 else m["k"] * (m["Km"] + m["C0"])
    prev = None
    for th in (0.0, 0.25, 0.5, 0.75, 1.0):
        q = dict(m, k=th * k_match, Vmax=(1 - th) * Vmax)
        _, C = solve(L, q)
        if prev is not None and np.any(C < prev - TOL * m["C0"]):
            order_bad += 1
        prev = C
report("Theorem 2, ordering: C rises pointwise as the linear share rises; violations in %d"
       " random models: %d" % (TRIALS // 2, order_bad))

sign_bad = {"L": 0, "k": 0, "Vmax": 0, "Km": 0, "D (v=0)": 0}
for _ in range(TRIALS // 2):
    m, L = random_model()
    base = cmin(L, m)
    f = float(rng.uniform(1.05, 1.5))
    if cmin(L * f, m) > base + TOL * m["C0"]:
        sign_bad["L"] += 1
    if m["k"] > 0 and cmin(L, dict(m, k=m["k"] * f)) > base + TOL * m["C0"]:
        sign_bad["k"] += 1
    if m["Vmax"] > 0 and cmin(L, dict(m, Vmax=m["Vmax"] * f)) > base + TOL * m["C0"]:
        sign_bad["Vmax"] += 1
    if m["Vmax"] > 0 and cmin(L, dict(m, Km=m["Km"] * f)) < base - TOL * m["C0"]:
        sign_bad["Km"] += 1
    s = dict(m, v=0.0)
    if cmin(L, dict(s, D=m["D"] * f)) < cmin(L, s) - TOL * m["C0"]:
        sign_bad["D (v=0)"] += 1
report("Theorem 2, parameter directions: wrong-direction cases in %d random models: %s"
       % (TRIALS // 2, sign_bad))

# ---------------------------------------------------------------- Theorem 3
low_bad, up_bad = 0, 0
for _ in range(TRIALS):
    m, L = random_model(flow=False)
    # For pure linear uptake the upper bound is an equality, so plain grid error could cross it.
    # Richardson extrapolation from grids N and 2N removes the h^2 error before comparing.
    x, C = solve(L, m)
    C = (4 * solve(L, m, 2 * N)[1][::2] - C) / 3
    R0 = R(m["C0"], m)
    lam = math.sqrt(R0 / (m["D"] * m["C0"]))
    lower = m["C0"] - R0 * x * (L - x) / (2 * m["D"])
    # written with exponentials so that cosh cannot overflow for large lam L
    upper = m["C0"] * (np.exp(-lam * x) + np.exp(-lam * (L - x))) / (1 + np.exp(-lam * L))
    low_bad += int(np.any(C < lower - TOL * m["C0"]))
    up_bad += int(np.any(C > upper + TOL * m["C0"]))
report("Theorem 3, sandwich: violations in %d random models: lower %d, upper %d" % (TRIALS, low_bad, up_bad))

bracket_bad, ratios = 0, []
for _ in range(60):
    m, _ = random_model(flow=False)
    m["v"] = 0.0
    Cs = float(rng.uniform(0.1, 0.7)) * m["C0"]
    R0 = R(m["C0"], m)
    lam = math.sqrt(R0 / (m["D"] * m["C0"]))
    Lo = math.sqrt(8 * m["D"] * (m["C0"] - Cs) / R0)
    Hi = 2 / lam * math.acosh(m["C0"] / Cs)
    a, b = Lo * 0.9, Hi * 1.1      # bisection on a bracket that must contain L_max
    for _ in range(50):
        c = 0.5 * (a + b)
        if cmin(c, m, 400) > Cs:
            a = c
        else:
            b = c
    Lmax = 0.5 * (a + b)
    bracket_bad += int(not (Lo * (1 - 1e-3) <= Lmax <= Hi * (1 + 1e-3)))
    ratios.append((Lmax - Lo) / (Hi - Lo))
report("Theorem 3, L_max bracket: violations in 60 random models: %d (L_max sits %.0f%%-%.0f%% of the"
       " way across the bracket)" % (bracket_bad, 100 * min(ratios), 100 * max(ratios)))

# Baseline numbers quoted on the slides
b = dict(D=bvp.D, v=0.0, k=0.0, Vmax=bvp.VMAX, Km=bvp.KM, C0=bvp.C0)
R0 = R(bvp.C0, b)
lam = math.sqrt(R0 / (bvp.D * bvp.C0))
Cs = 10 * bvp.UM_PER_MMHG
L_base = 150.0
report("Baseline: R0 = %.4f uM/s, lam = %.5f 1/um, phi = lam L = %.3f at L = 150" % (R0, lam, lam * L_base))
report("    at L = 150:  %.3f <= C_min <= %.3f uM   (MM %.3f, combined %.3f, linear %.3f)" % (
    bvp.C0 - R0 * L_base ** 2 / (8 * bvp.D), bvp.C0 / math.cosh(lam * L_base / 2),
    cmin(L_base, b), cmin(L_base, dict(b, k=0.5 * bvp.K_MATCH, Vmax=0.5 * bvp.VMAX)),
    cmin(L_base, dict(b, k=bvp.K_MATCH, Vmax=0.0))))
report("    L_max bracket for C* = %.1f uM:  %.1f <= L_max <= %.1f um" % (
    Cs, math.sqrt(8 * bvp.D * (bvp.C0 - Cs) / R0), 2 / lam * math.acosh(bvp.C0 / Cs)))

# ---------------------------------------------------------------- Theorem 4
disc_bad, bound_bad, ratios = 0, 0, []
for _ in range(120):
    m, L = random_model()
    # keep the problem smooth and well resolved so a fine grid can act as the reference
    n = 200
    h = L / n
    if h * abs(m["v"]) / (2 * m["D"]) > 1:
        continue
    x, C = solve(L, m, n)
    disc_bad += int(C[1:-1].min() < -1e-14 * m["C0"] or C[1:-1].max() >= m["C0"])
    xf, Cf = solve(L, m, 3200)
    ref = Cf[::16]                  # a grid 16 times finer stands in for the exact solution
    err = np.max(np.abs(C - ref))
    hf = L / 3200
    y1 = np.gradient(Cf, hf)
    y2 = (m["v"] * y1 + R(Cf, m)) / m["D"]
    y3 = (m["v"] * y2 + R1(Cf, m) * y1) / m["D"]
    y4 = (m["v"] * y3 + R2(Cf, m) * y1 ** 2 + R1(Cf, m) * y2) / m["D"]
    M3, M4 = np.max(np.abs(y3)), np.max(np.abs(y4))
    bound = h ** 2 * (m["D"] * M4 + 2 * abs(m["v"]) * M3) / (12 * R1(m["C0"], m))
    bound_bad += int(err > bound * 1.001)
    ratios.append(err / bound)
report("Theorem 4: %d random models with h|v|/(2D) <= 1: discrete bound violations %d, error-bound"
       " violations %d" % (len(ratios), disc_bad, bound_bad))
report("    observed error / theoretical bound: largest %.3f, median %.1e" % (max(ratios), np.median(ratios)))

its, drops = [], []
for _ in range(TRIALS):
    m, L = random_model()
    if m["Vmax"] == 0:              # the linear case needs no Newton iteration
        continue
    it, drop = newton_path(L, m, 400)
    its.append(it)
    drops.append(drop)
report("Theorem 4(c), Newton from C = 0: converged in all %d nonlinear models; iterations median %d,"
       " max %d; largest downward move of any iterate = %.1e of C0" % (
           len(its), np.median(its), max(its), max(drops)))
for L_test in (150.0, 300.0):
    it, drop = newton_path(L_test, dict(D=bvp.D, v=0.0, k=0.0, Vmax=bvp.VMAX, Km=bvp.KM, C0=bvp.C0), 400)
    report("    baseline MM at L = %.0f: Newton from C = 0 takes %d iterations, no step halving" % (L_test, it))

report("runtime %.1f s" % (time.time() - t0))
with open(os.path.join(HERE, "theorem_checks.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
