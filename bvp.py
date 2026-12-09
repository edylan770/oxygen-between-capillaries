# MATH 685 Final Project: oxygen in the tissue between two capillaries
# These are the solvers for the boundary value problem
#
#     D C''(x) - v C'(x) - k C(x) - Vmax C(x) / (Km + C(x)) = 0,    0 < x < L,
#     C(0) = C(L) = C0.
#
# C = oxygen concentration, x = distance from the first capillary, L = distance between the
# two capillaries. Units are micrometers (um), seconds (s) and micromolar (uM).
#
# Setting some of the parameters to zero gives the special cases:
#     Vmax = 0          flow + linear uptake            exact solution (exponentials)
#     v = 0             combined uptake                 linear + Michaelis-Menten
#     v = 0, Vmax = 0   linear uptake                   exact solution (cosh)
#     v = 0, k = 0      Michaelis-Menten uptake
#
# What is in here: finite differences (a tridiagonal system solved with the Thomas algorithm,
# and Newton's method with step halving when the uptake is nonlinear), shooting (RK4 with linear
# interpolation or the secant method), the exact solution for linear uptake, and the secant
# method for the largest capillary spacing.

import math
import numpy as np

# ---------------- baseline parameters ----------------
D = 2000.0                  # oxygen diffusion coefficient in tissue, um^2/s  (= 2e-5 cm^2/s)
C0 = 50.0                   # oxygen at the capillary walls, uM  (about 37 mmHg)
VMAX = 25.0                 # largest uptake rate, uM/s  (about 3.2 mL O2 per 100 g per min, like the brain)
KM = 1.0                    # Michaelis constant, uM  (oxygen level where uptake is Vmax/2)
K_MATCH = VMAX / (KM + C0)  # linear rate that uses the same oxygen as Michaelis-Menten at C = C0 (about 0.49 1/s)
UM_PER_MMHG = 1.34          # uM of dissolved oxygen per mmHg at 37 C


# ---------------- uptake law (how fast the cells use oxygen) ----------------
def uptake(C, k, Vmax, Km, clip=True):
    """Uptake R(C) = k C + Vmax C / (Km + C). With clip=True a negative C counts as 0, since cells
    can't use negative oxygen. It also keeps Newton away from C = -Km, where R blows up."""
    if clip:
        C = np.maximum(C, 0.0)
    return k * C + Vmax * C / (Km + C)


def uptake_slope(C, k, Vmax, Km):
    """R'(C) = k + Vmax Km / (Km + C)^2, and 0 where C < 0 to match the clipping in uptake."""
    Cp = np.maximum(C, 0.0)
    return np.where(C >= 0, k + Vmax * Km / (Km + Cp) ** 2, 0.0)


# ---------------- exact solution: linear uptake (Vmax = 0) ----------------
def exact_linear_coefficients(L, D=D, v=0.0, k=K_MATCH, C0=C0):
    """Coefficients of the exact solution of D C'' - v C' - k C = 0. Trying C = e^(r x) gives
    D r^2 - v r - k = 0, so r1 = (v + s)/(2D) > 0 and r2 = (v - s)/(2D) < 0 with s = sqrt(v^2 + 4 D k).
    I wrote C = A e^(r1 (x - L)) + B e^(r2 x) so nothing overflows, and A, B come from C(0) = C(L) = C0."""
    s = math.sqrt(v * v + 4 * D * k)
    r1 = (v + s) / (2 * D)
    r2 = (v - s) / (2 * D)
    A, B = np.linalg.solve([[math.exp(-r1 * L), 1.0], [1.0, math.exp(r2 * L)]], [C0, C0])
    return A, B, r1, r2


def exact_linear(x, L, D=D, v=0.0, k=K_MATCH, C0=C0):
    """The exact C(x). When v = 0 it is C0 cosh(lam (x - L/2)) / cosh(lam L/2) with lam = sqrt(k/D)."""
    A, B, r1, r2 = exact_linear_coefficients(L, D, v, k, C0)
    return A * np.exp(r1 * (np.asarray(x) - L)) + B * np.exp(r2 * np.asarray(x))


def exact_linear_min(L, D=D, v=0.0, k=K_MATCH, C0=C0):
    """Where the exact solution is smallest (the x* with C'(x*) = 0), and the value there."""
    A, B, r1, r2 = exact_linear_coefficients(L, D, v, k, C0)
    xs = (r1 * L + math.log(-B * r2 / (A * r1))) / (r1 - r2)
    return xs, A * math.exp(r1 * (xs - L)) + B * math.exp(r2 * xs)


# ---------------- tridiagonal solver ----------------
def thomas(lower, diag, upper, rhs):
    """Thomas algorithm for a tridiagonal system (Gaussian elimination without pivoting), O(n) work.
    lower = the diagonal below the main one (length n-1), diag = the main diagonal (length n),
    upper = the diagonal above it (length n-1). Leaving out pivoting is OK when the matrix is
    diagonally dominant."""
    n = len(diag)
    c = np.empty(n - 1)          # modified super-diagonal
    d = np.empty(n)              # modified right-hand side, becomes the solution
    piv = diag[0]
    d[0] = rhs[0] / piv
    for i in range(1, n):        # forward elimination
        c[i - 1] = upper[i - 1] / piv
        piv = diag[i] - lower[i - 1] * c[i - 1]
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / piv
    for i in range(n - 2, -1, -1):   # back substitution
        d[i] -= c[i] * d[i + 1]
    return d


# ---------------- finite differences ----------------
def fd_coefficients(h, D=D, v=0.0, upwind=False):
    """The weights (lower, center, upper) of C[i-1], C[i], C[i+1] when D C'' - v C' is replaced by differences.
    Central:  D (C[i-1] - 2 C[i] + C[i+1]) / h^2 - v (C[i+1] - C[i-1]) / (2h)     (second order).
    Upwind (v >= 0): uses the backward difference (C[i] - C[i-1]) / h for C'          (first order).
    With central differences the upper weight D/h^2 - v/(2h) is >= 0 exactly when h v / (2D) <= 1
    (see (10.18) in the book, with p = v/D). Then the solution doesn't oscillate, and with any
    uptake (k > 0 or Vmax > 0) the matrix is strictly diagonally dominant."""
    if upwind:
        return D / h**2 + v / h, -2 * D / h**2 - v / h, D / h**2
    return D / h**2 + v / (2 * h), -2 * D / h**2, D / h**2 - v / (2 * h)


def solve_fd(L, N=400, D=D, v=0.0, k=0.0, Vmax=0.0, Km=KM, C0=C0, upwind=False,
             damped=True, tol=1e-10, maxit=200, start="wall"):
    """Finite differences with N subintervals (h = L/N, the unknowns are C[1], ..., C[N-1]).
    If Vmax = 0 the system is linear, so it is just one tridiagonal solve.
    Otherwise it uses Newton's method, where each step is a tridiagonal solve.
    start="wall" starts Newton at C = C0 (fast when the tissue has plenty of oxygen).
    start="zero" starts at C = 0. With damped=False this is the iteration in Theorem 4(c),
    which goes up monotonically to the solution for any parameters.
    damped=True halves the step until the residual goes down.
    Returns x, C (with the boundary values) and a dict with the iteration history."""
    h = L / N
    n = N - 1
    x = np.linspace(0.0, L, N + 1)
    lo, ce, up = fd_coefficients(h, D, v, upwind)
    bc = np.zeros(n)
    bc[0] = lo * C0              # the known boundary values go on the right-hand side
    bc[-1] = up * C0
    lower = np.full(n - 1, lo)
    upper = np.full(n - 1, up)

    if Vmax == 0:                # linear: lo C[i-1] + (ce - k) C[i] + up C[i+1] = -(boundary terms)
        C = thomas(lower, np.full(n, ce - k), upper, -bc)
        info = {'iterations': 0, 'steps': [], 'residuals': [], 'halvings': 0, 'converged': True}
        return x, np.concatenate([[C0], C, [C0]]), info

    def residual(C):
        F = ce * C - uptake(C, k, Vmax, Km) + bc
        F[1:] += lo * C[:-1]
        F[:-1] += up * C[1:]
        return F

    C = np.full(n, C0) if start == "wall" else np.zeros(n)   # initial guess
    steps, residuals, halvings = [], [], 0
    for it in range(maxit):
        F = residual(C)
        normF = np.max(np.abs(F))
        residuals.append(normF)
        dC = thomas(lower, ce - uptake_slope(C, k, Vmax, Km), upper, -F)    # Newton: J dC = -F
        t = 1.0
        if damped:
            while t > 1e-8 and np.max(np.abs(residual(C + t * dC))) >= normF:
                t /= 2
                halvings += 1
        C = C + t * dC
        steps.append(np.max(np.abs(t * dC)))
        if steps[-1] < tol * C0:
            info = {'iterations': it + 1, 'steps': steps, 'residuals': residuals,
                    'halvings': halvings, 'converged': True}
            return x, np.concatenate([[C0], C, [C0]]), info
        if not np.all(np.isfinite(C)):
            break
    info = {'iterations': len(steps), 'steps': steps, 'residuals': residuals,
            'halvings': halvings, 'converged': False}
    return x, np.concatenate([[C0], C, [C0]]), info


def minimum(x, C):
    """The smallest value of C and where it is. To get between grid points it uses the vertex of
    the parabola through the smallest grid value and its two neighbors."""
    i = int(np.argmin(C))
    if i == 0 or i == len(C) - 1:
        return x[i], C[i]
    cl, cm, cr = C[i - 1], C[i], C[i + 1]
    curv = cl - 2 * cm + cr
    if curv <= 0:
        return x[i], cm
    t = 0.5 * (cl - cr) / curv                 # where the vertex is, in units of h from x[i]
    return x[i] + t * (x[1] - x[0]), cm - 0.25 * (cl - cr) * t


def cmin(L, **model):
    """C_min for capillary spacing L, using finite differences."""
    x, C, info = solve_fd(L, **model)
    if not info['converged']:
        raise RuntimeError("Newton's method did not converge for L = %g" % L)
    return minimum(x, C)[1]


# ---------------- shooting ----------------
def shoot(s, L, D=D, v=0.0, k=0.0, Vmax=0.0, Km=KM, C0=C0, N=2000, path=False):
    """Solves the IVP C(0) = C0, C'(0) = s with RK4 (formula (7.52) in the book) using N steps.
    As a first order system it is  C' = W,  W' = (v W + R(C)) / D.
    Returns C(L), or all the C values if path=True."""
    h = L / N
    clip = Vmax > 0              # no clipping in the linear case, so C(L) stays linear in s (the interpolation needs this)

    def f(c, w):
        if clip and c < 0:
            c = 0.0
        return w, (v * w + k * c + Vmax * c / (Km + c)) / D

    c, w = C0, s
    out = [c]
    for _ in range(N):
        k1c, k1w = f(c, w)
        k2c, k2w = f(c + h / 2 * k1c, w + h / 2 * k1w)
        k3c, k3w = f(c + h / 2 * k2c, w + h / 2 * k2w)
        k4c, k4w = f(c + h * k3c, w + h * k3w)
        c += h / 6 * (k1c + 2 * k2c + 2 * k3c + k4c)
        w += h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
        if path:
            out.append(c)
    return np.array(out) if path else c


def shoot_linear(L, s1=0.0, s2=-1.0, **model):
    """Linear case (Vmax = 0): C(L) is a linear function of the slope s, so two shots and
    linear interpolation give the slope that hits C(L) = C0."""
    C0_ = model.get('C0', C0)
    b1 = shoot(s1, L, **model)
    b2 = shoot(s2, L, **model)
    return s1 + (C0_ - b1) * (s2 - s1) / (b2 - b1)


def shoot_secant(L, s0=-0.5, s1=-1.0, tol=1e-8, maxit=50, **model):
    """Nonlinear case: the secant method on g(s) = C(L; s) - C0. Returns the slope and the number of iterations."""
    C0_ = model.get('C0', C0)
    g0 = shoot(s0, L, **model) - C0_
    g1 = shoot(s1, L, **model) - C0_
    for it in range(maxit):
        s0, g0, s1 = s1, g1, s1 - g1 * (s1 - s0) / (g1 - g0)
        g1 = shoot(s1, L, **model) - C0_
        if abs(g1) < tol:
            return s1, it + 1
    raise RuntimeError("secant shooting did not converge")


# ---------------- largest capillary spacing ----------------
def max_spacing(C_crit, L0=100.0, L1=150.0, tol=1e-6, maxit=50, **model):
    """The largest spacing L with C_min >= C_crit, from the secant method on g(L) = C_min(L) - C_crit.
    Every value of g is a whole boundary value problem solve. If the secant method doesn't
    converge or leaves [10, 3000] um, it switches to bisection on that interval.
    Returns L and the number of iterations."""
    g = lambda L: cmin(L, **model) - C_crit
    g0, g1 = g(L0), g(L1)
    for it in range(maxit):
        if g1 == g0:
            break
        L2 = L1 - g1 * (L1 - L0) / (g1 - g0)
        if not (10.0 <= L2 <= 3000.0):
            break
        L0, g0, L1, g1 = L1, g1, L2, g(L2)
        if abs(L1 - L0) < tol * L1:
            return L1, it + 1
    a, b = 10.0, 3000.0          # bisection as a backup, g(a) > 0 > g(b)
    for it in range(200):
        m = 0.5 * (a + b)
        if g(m) > 0:
            a = m
        else:
            b = m
        if b - a < tol * m:
            return m, it + 1
    raise RuntimeError("max_spacing did not converge")
