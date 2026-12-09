# MATH 685 Final Project: all the results and figures
# Run it from this folder:   python make_figures.py
# It saves the plots in figures/ and the numbers in results.txt (these are the numbers on the slides).
#
# The three uptake models I compare. They all use the same amount of oxygen at the capillary
# wall, R(C0) = 24.5 uM/s, so any difference comes from the shape of R(C):
#     MM    Michaelis-Menten     k = 0,              Vmax = 25 uM/s
#     LIN   linear               k = 0.49 1/s,       Vmax = 0
#     COMB  combined (50/50)     k = 0.245 1/s,      Vmax = 12.5 uM/s

import os
import math
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker
from matplotlib import font_manager

import bvp

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
t_start = time.time()

# ---------------- models and baseline ----------------
MM = dict(k=0.0, Vmax=bvp.VMAX)
LIN = dict(k=bvp.K_MATCH, Vmax=0.0)


def mix(theta):
    """Combined model: a fraction theta of the uptake at C0 is linear and the rest is Michaelis-Menten."""
    return dict(k=theta * bvp.K_MATCH, Vmax=(1 - theta) * bvp.VMAX)


COMB = mix(0.5)
MODELS = [("Michaelis–Menten", MM), ("combined (50/50)", COMB), ("linear", LIN)]
L_BASE = 150.0                       # baseline capillary spacing, um
C_CRIT = 10 * bvp.UM_PER_MMHG        # 10 mmHg (13.4 uM), a common cutoff for hypoxia

# ---------------- colors and fonts for the plots ----------------
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]       # blues from light to dark (for increasing Pe)
MODEL_COLORS = [BLUE, ORANGE, AQUA]                                 # MM, COMB, LIN have the same color in every figure

# Segoe UI if it is installed, otherwise matplotlib's default font
family = "Segoe UI" if any(f.name == "Segoe UI" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": family, "mathtext.fontset": "dejavusans",
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 11.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "text.color": INK, "axes.titleweight": "semibold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "lines.linewidth": 2.0, "lines.markersize": 7, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})

lines = []


def report(text=""):
    print(text)
    lines.append(text)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ---------------- figure 1: the setup, tissue between two capillaries ----------------
def fig_setup():
    x, C, _ = bvp.solve_fd(L_BASE, **MM)
    xm, cm = bvp.minimum(x, C)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    w = 9                                # width of each capillary in the picture, um
    ax.axvspan(0, L_BASE, color="#f4f3ef", lw=0)
    for a in (-w, L_BASE):
        ax.axvspan(a, a + w, color=RED, lw=0)
    for xc in (-w / 2, L_BASE + w / 2):
        ax.text(xc, 30, "capillary", rotation=90, color="white", ha="center", va="center",
                fontsize=12, fontweight="semibold")
    ax.plot(x, C, color=BLUE, lw=2.6)
    ax.plot([xm], [cm], "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=5)
    ax.annotate("lowest oxygen $C_{min}$\n(at the middle when there is no flow)", (xm, cm),
                xytext=(84, 11), textcoords="data", ha="left", va="center", fontsize=11.5,
                color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    for x0, x1 in ((4, 34), (L_BASE - 4, L_BASE - 34)):
        ax.annotate("", (x1, 60), (x0, 60), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4))
    ax.text(19, 61.5, "O$_2$ diffuses in", ha="center", va="bottom", fontsize=11.5, color=INK2)
    ax.text(L_BASE - 19, 61.5, "O$_2$ diffuses in", ha="center", va="bottom", fontsize=11.5, color=INK2)
    ax.text(L_BASE / 2, 60, "cells consume O$_2$ everywhere", ha="center", va="center", fontsize=11.5, color=INK2)
    ax.text(4, 52, "$C(0) = C_0$", fontsize=11.5, color=INK2, va="bottom")
    ax.text(L_BASE - 4, 52, "$C(L) = C_0$", fontsize=11.5, color=INK2, ha="right", va="bottom")
    ax.annotate("", (L_BASE, 3), (0, 3), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.2))
    ax.text(L_BASE / 2, 4.5, "capillary spacing L", ha="center", fontsize=11.5, color=INK2)
    ax.set_xlim(-w - 1, L_BASE + w + 1)
    ax.set_ylim(0, 67)
    ax.set_xlabel("distance from the first capillary, x (µm)")
    ax.set_ylabel("oxygen concentration C (µM)")
    ax.grid(False)
    save(fig, "fig1_setup.png")


# ---------------- figure 2: the three uptake laws ----------------
def fig_uptake():
    c = np.linspace(0, 56, 800)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for (name, m), col in zip(MODELS, MODEL_COLORS):
        r = bvp.uptake(c, m["k"], m["Vmax"], bvp.KM)
        ax.plot(c, r, color=col, label=name)
    ax.axvline(bvp.C0, color=MUTED, ls="--", lw=1)
    ax.text(bvp.C0 - 0.7, 26.2, "at the capillary level $C_0$ all three consume 24.5 µM/s",
            ha="right", va="bottom", fontsize=11, color=INK2)
    ax.set_title("Michaelis–Menten cells use O$_2$ at nearly full rate until it is almost gone",
                 loc="left", fontsize=13)
    ax.set_xlim(0, 56)
    ax.set_ylim(0, 30)
    ax.set_xlabel("oxygen concentration C (µM)")
    ax.set_ylabel("uptake rate R(C) (µM/s)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02))
    save(fig, "fig2_uptake.png")


# ---------------- checking the solvers: exact solutions, order of accuracy, Newton, shooting ----------------
def verification():
    report("== Verification")
    out = {}
    Ns = [25, 50, 100, 200, 400]
    # linear uptake has an exact solution, so I can measure the error and the order directly
    for Pe in [0.0, 5.0]:
        v = Pe * bvp.D / L_BASE
        errs = []
        for N in Ns:
            x, C, _ = bvp.solve_fd(L_BASE, N=N, v=v, **LIN)
            errs.append(np.max(np.abs(C - bvp.exact_linear(x, L_BASE, v=v))))
        rates = [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]
        out[Pe] = errs
        report("  linear, Pe = %g: FD max errors %s; observed orders %s"
               % (Pe, " ".join("%.2e" % e for e in errs), " ".join("%.2f" % r for r in rates)))
    # exact slope C'(0) for linear uptake with no flow, to compare with shooting
    lam = math.sqrt(bvp.K_MATCH / bvp.D)
    s_exact = -bvp.C0 * lam * math.tanh(lam * L_BASE / 2)
    s_shoot = bvp.shoot_linear(L_BASE, **LIN)
    path = bvp.shoot(s_shoot, L_BASE, path=True, **LIN)
    xs = np.linspace(0, L_BASE, len(path))
    report("  linear shooting (2 shots + interpolation): slope %.10f vs exact %.10f; max error %.1e"
           % (s_shoot, s_exact, np.max(np.abs(path - bvp.exact_linear(xs, L_BASE)))))
    # the nonlinear models: Newton (finite differences) against secant shooting
    newton = {}
    for name, m in [("combined", COMB), ("Michaelis-Menten", MM)]:
        x, C, info = bvp.solve_fd(L_BASE, **m)
        s, its = bvp.shoot_secant(L_BASE, **m)
        cmin_shoot = np.min(bvp.shoot(s, L_BASE, path=True, **m))
        newton[name] = info
        report("  %s, L = 150: Newton %d iterations, step sizes %s; C_min FD %.4f, shooting %.4f (%d secant its)"
               % (name, info["iterations"], " ".join("%.0e" % t for t in info["steps"]),
                  bvp.minimum(x, C)[1], cmin_shoot, its))
    # for linear uptake the largest spacing has a closed form, so the secant search can be checked
    Lm, its = bvp.max_spacing(C_CRIT, **LIN)
    report("  largest spacing, linear: secant %.4f um (%d its) vs closed form (2/lam) arccosh(C0/Ccrit) = %.4f um"
           % (Lm, its, 2 / lam * math.acosh(bvp.C0 / C_CRIT)))

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axs[0]
    hs = np.array([L_BASE / N for N in Ns])
    for Pe, col, lab in [(0.0, BLUE, "no flow (cosh solution)"), (5.0, ORANGE, "with flow, Pe = 5 (exponentials)")]:
        ax.loglog(hs, out[Pe], "o-", color=col, label=lab, mec="white", mew=1.2)
    ref = out[0.0][0] * (hs / hs[0]) ** 2
    ax.loglog(hs, ref * 0.45, "--", color=MUTED, lw=1.3)
    ax.text(hs[2], ref[2] * 0.3, "slope 2", color=INK2, fontsize=11, ha="left", va="top")
    ax.set_xticks(hs)
    ax.set_xticklabels(["%g" % h for h in hs])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("grid spacing h (µm)")
    ax.set_ylabel("max error vs exact solution (µM)")
    ax.set_title("Finite differences are second order", loc="left")
    ax.legend(loc="upper left")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax = axs[1]
    st = newton["combined"]["steps"]
    ax.semilogy(range(1, len(st) + 1), st, "o-", color=BLUE, mec="white", mew=1.2)
    for i, t in enumerate(st):
        ax.annotate("%.0e" % t, (i + 1, t), xytext=(8, 4), textcoords="offset points", fontsize=10.5, color=INK2)
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("size of the Newton step (µM)")
    ax.set_title("Newton converges quadratically", loc="left")
    ax.set_xticks(range(1, len(st) + 1))
    ax.set_xlim(0.6, len(st) + 0.9)
    save(fig, "fig3_verification.png")


def fig_shooting():
    """Picture of shooting: two guessed slopes that miss on either side, and the interpolated slope that hits C(L) = C0."""
    s1, s2 = -0.5, -1.0
    s_star = bvp.shoot_linear(L_BASE, s1, s2, **LIN)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    xs = np.linspace(0, L_BASE, 2001)
    for s, col, ls, lab in [(s1, MUTED, "--", "shot 1: slope %.1f" % s1), (s2, MUTED, ":", "shot 2: slope %.1f" % s2),
                            (s_star, BLUE, "-", "interpolated slope %.3f" % s_star)]:
        p = bvp.shoot(s, L_BASE, path=True, **LIN)
        ax.plot(xs, p, color=col, ls=ls, lw=2.0 if col == BLUE else 1.6, label=lab)
    ax.plot([L_BASE], [bvp.C0], "o", color=RED, ms=9, mec="white", mew=1.5, zorder=5)
    ax.annotate("target\n$C(L) = C_0$", (L_BASE, bvp.C0), xytext=(10, -8), textcoords="offset points",
                ha="left", va="top", fontsize=11.5, color=INK2)
    ax.set_xlim(-4, 182)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("C (µM)")
    ax.set_title("Shooting: guess the slope $C'(0)$, solve an IVP with RK4", loc="left")
    ax.legend(loc="upper left")
    save(fig, "fig4_shooting.png")


# ---------------- Q1 and Q2: how much the uptake law matters ----------------
def mechanisms():
    report("== Q1/Q2: mechanism (same uptake at C0; theta = linear share)")
    thetas = np.linspace(0, 1, 11)       # theta = 0 is pure Michaelis-Menten, theta = 1 is pure linear
    cm, Lm = [], []
    for th in thetas:
        m = mix(th)
        cm.append(bvp.cmin(L_BASE, **m))
        Lm.append(bvp.max_spacing(C_CRIT, **m)[0])
    for th, a, b in zip(thetas, cm, Lm):
        report("  theta = %.1f: C_min(L=150) = %6.3f uM, largest spacing for C >= %.1f uM: %6.1f um"
               % (th, a, C_CRIT, b))

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ax = axs[0]
    for (name, m), col in zip(MODELS, MODEL_COLORS):
        x, C, _ = bvp.solve_fd(L_BASE, **m)
        xm, c_min = bvp.minimum(x, C)
        ax.plot(x, C, color=col, label="%s:  $C_{min}$ = %.1f µM" % (name, c_min))
        ax.plot([xm], [c_min], "o", color=col, mec="white", mew=1.2)
    ax.axhline(C_CRIT, color=RED, ls="--", lw=1.2)
    ax.text(148, C_CRIT - 1.2, "hypoxia cutoff ≈ 10 mmHg (13.4 µM)", fontsize=11, color=INK2,
            ha="right", va="top")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("oxygen C (µM)")
    ax.set_ylim(0, 60)
    ax.set_title("Oxygen profiles, spacing L = 150 µm", loc="left")
    ax.legend(loc="upper center", fontsize=11)
    ax = axs[1]
    ax.plot(thetas, Lm, "-", color=INK2, lw=1.6)
    for th, col in zip([0.0, 0.5, 1.0], MODEL_COLORS):
        i = int(round(th * 10))
        ax.plot([th], [Lm[i]], "o", color=col, ms=9, mec="white", mew=1.5, zorder=5)
        ax.annotate("%.0f µm" % Lm[i], (th, Lm[i]), xytext=(0, 12), textcoords="offset points",
                    ha="center", fontsize=11.5, color=INK2)
    ax.set_xlabel("share of uptake that is linear  (0 = Michaelis–Menten, 1 = linear)")
    ax.set_ylabel("largest spacing L (µm)")
    ax.set_title("Largest spacing keeping C ≥ 13.4 µM", loc="left")
    ax.set_ylim(min(Lm) * 0.85, max(Lm) * 1.12)
    save(fig, "fig5_mechanisms.png")
    return thetas, cm, Lm


# ---------------- Q3: halve and double each parameter (combined model, L = 150) ----------------
def parameters():
    report("== Q3: halve / double each parameter (combined model, L = 150 um)")
    base = bvp.cmin(L_BASE, **COMB)
    report("  baseline C_min = %.3f uM" % base)
    rows = []
    for name in ["D", "k", "Vmax", "Km", "L"]:
        vals = []
        for f in (0.5, 2.0):            # halve it, then double it
            kw = dict(COMB)
            L = L_BASE
            if name == "D":
                kw["D"] = f * bvp.D
            elif name == "k":
                kw["k"] = f * COMB["k"]
            elif name == "Vmax":
                kw["Vmax"] = f * COMB["Vmax"]
            elif name == "Km":
                kw["Km"] = f * bvp.KM
            else:
                L = f * L_BASE
            vals.append(bvp.cmin(L, **kw))
        rows.append((name, vals[0], vals[1]))
        report("  %-5s halved -> %7.3f uM   doubled -> %7.3f uM" % (name, vals[0], vals[1]))
    # with v = 0, C_min only depends on L^2/D, so doubling D should be the same as dividing L by sqrt(2)
    a = bvp.cmin(L_BASE, D=2 * bvp.D, **COMB)
    b = bvp.cmin(L_BASE / math.sqrt(2), **COMB)
    report("  check of the L^2/D scaling: C_min(2D, L) = %.6f, C_min(D, L/sqrt2) = %.6f" % (a, b))
    report("  rule of thumb (pure MM, zero order): C_min ~ C0 - Vmax L^2/(8D) = %.2f uM at L = 150 (FD: %.2f)"
           % (bvp.C0 - bvp.VMAX * L_BASE**2 / (8 * bvp.D), bvp.cmin(L_BASE, **MM)))

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    names = {"D": "diffusion D", "k": "linear rate k", "Vmax": "max uptake $V_{max}$",
             "Km": "half-saturation $K_m$", "L": "spacing L"}
    order = sorted(rows, key=lambda r: abs(r[2] - r[1]))
    ys = np.arange(len(order))
    for y, (name, lo, hi) in zip(ys, order):
        for val, off, col in [(lo, 0.19, BLUE), (hi, -0.19, ORANGE)]:
            ax.barh(y + off, val - base, left=base, height=0.34, color=col, edgecolor="white", linewidth=1)
            ax.annotate("%.1f" % val, (val, y + off), xytext=(5 if val >= base else -5, 0),
                        textcoords="offset points", ha="left" if val >= base else "right",
                        va="center", fontsize=10.5, color=INK2)
    ax.axvline(base, color=INK, lw=1.2)
    ax.text(base - 0.6, -0.72, "baseline %.1f µM" % base, ha="right", va="top", fontsize=11, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([names[r[0]] for r in order])
    ax.set_ylim(-1.05, len(order) - 0.45)
    ax.set_xlabel("minimum oxygen $C_{min}$ (µM)")
    ax.set_xlim(-6, 50)
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[matplotlib.patches.Patch(color=BLUE, label="parameter halved"),
                       matplotlib.patches.Patch(color=ORANGE, label="parameter doubled")], loc="lower right")
    ax.set_title("What happens to $C_{min}$ when one parameter changes", loc="left")
    save(fig, "fig6_parameters.png")
    return base, rows


# ---------------- Q4: the largest capillary spacing ----------------
def spacing():
    report("== Q4: largest spacing")
    Ls = np.arange(20.0, 321.0, 5.0)
    curves = []
    for name, m in MODELS:
        curves.append([bvp.cmin(L, **m) for L in Ls])
    crits = np.arange(1.0, 30.01, 1.0)
    Lmax = []
    for name, m in MODELS:
        Lmax.append([bvp.max_spacing(c, **m)[0] for c in crits])
    for (name, m), Lc in zip(MODELS, Lmax):
        report("  %-17s largest spacing for C >= 13.4 uM: %.1f um (half of it = distance to the capillary %.1f um);"
               " for C >= 1 uM: %.1f um" % (name, bvp.max_spacing(C_CRIT, **m)[0], bvp.max_spacing(C_CRIT, **m)[0] / 2, Lc[0]))
    report("  zero-order estimate for MM, C_min = 0: sqrt(8 D C0 / Vmax) = %.1f um" % math.sqrt(8 * bvp.D * bvp.C0 / bvp.VMAX))
    for vm in (bvp.VMAX / 2, bvp.VMAX / 4):
        report("  MM with Vmax = %.2f uM/s: largest spacing for C >= 13.4 uM = %.1f um"
               % (vm, bvp.max_spacing(C_CRIT, k=0.0, Vmax=vm)[0]))

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ax = axs[0]
    places = [((-6, -6), "right", "top"), ((6, 6), "left", "bottom"), ((-6, -6), "right", "top")]  # where each label goes, so it doesn't sit on a curve
    for (name, m), col, cv, (off, ha, va) in zip(MODELS, MODEL_COLORS, curves, places):
        ax.plot(Ls, cv, color=col, label=name)
        Lm = bvp.max_spacing(C_CRIT, **m)[0]
        ax.plot([Lm], [C_CRIT], "o", color=col, ms=8, mec="white", mew=1.4, zorder=5)
        ax.annotate("%.0f" % Lm, (Lm, C_CRIT), xytext=off, textcoords="offset points",
                    ha=ha, va=va, fontsize=11, color=INK2)
    ax.axhline(C_CRIT, color=RED, ls="--", lw=1.2)
    ax.text(24, C_CRIT + 1.2, "10 mmHg cutoff", ha="left", fontsize=11, color=INK2)
    ax.set_xlabel("capillary spacing L (µm)")
    ax.set_ylabel("minimum oxygen $C_{min}$ (µM)")
    ax.set_title("$C_{min}$ falls as capillaries move apart", loc="left")
    ax.set_ylim(0, 52)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.95))
    ax = axs[1]
    for (name, m), col, Lc in zip(MODELS, MODEL_COLORS, Lmax):
        ax.plot(crits, Lc, color=col, label=name)
    ax.axvline(C_CRIT, color=RED, ls="--", lw=1.2)
    ax.text(C_CRIT + 0.4, 100, "10 mmHg", ha="left", va="bottom", fontsize=11, color=INK2)
    ax.set_xlabel("required minimum oxygen $C_{crit}$ (µM)")
    ax.set_ylabel("largest spacing L (µm)")
    ax.set_title("Largest safe spacing (secant method on L)", loc="left")
    ax.legend(loc="upper right")
    save(fig, "fig7_spacing.png")


# ---------------- the flow term v C' ----------------
def transport():
    report("== Transport term (Pe = v L / D)")
    for Pe in [0.0, 1.0, 2.0, 5.0, 10.0]:
        v = Pe * bvp.D / L_BASE
        xs, cs = bvp.exact_linear_min(L_BASE, v=v)
        x, C, _ = bvp.solve_fd(L_BASE, v=v, **MM)
        xm, cm_ = bvp.minimum(x, C)
        report("  Pe = %4.1f (v = %6.2f um/s): linear (exact) min at x/L = %.3f, C_min = %.3f; "
               "MM (FD) min at x/L = %.3f, C_min = %.3f" % (Pe, v, xs / L_BASE, cs, xm / L_BASE, cm_))
    # measured interstitial flow speeds are about 0.1 to 2 um/s
    for v in [0.1, 2.0]:
        xs, cs = bvp.exact_linear_min(L_BASE, v=v)
        report("  realistic interstitial flow v = %.1f um/s (Pe = %.4f): linear min at x/L = %.4f, C_min = %.4f "
               "(no flow: 0.5000, %.4f)" % (v, v * L_BASE / bvp.D, xs / L_BASE, cs, bvp.exact_linear_min(L_BASE)[1]))
        report("      MM: C_min = %.4f (no flow %.4f)" % (bvp.cmin(L_BASE, v=v, **MM), bvp.cmin(L_BASE, **MM)))

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ax = axs[0]
    x = np.linspace(0, L_BASE, 801)
    for Pe, col in zip([0, 1, 2, 5, 10], RAMP):
        v = Pe * bvp.D / L_BASE
        ax.plot(x, bvp.exact_linear(x, L_BASE, v=v), color=col, label="Pe = %g" % Pe)
        xs, cs = bvp.exact_linear_min(L_BASE, v=v)
        ax.plot([xs], [cs], "o", color=col, mec="white", mew=1.2, zorder=5)
    ax.plot([L_BASE / 2, L_BASE / 2], [0, 44], color=MUTED, ls=":", lw=1.2)      # dotted line at L/2, stopped below the arrow
    ax.text(L_BASE / 2 + 1.5, 1.0, "L/2", ha="left", va="bottom", fontsize=11, color=INK2)
    ax.annotate("", (98, 46.5), (52, 46.5), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))
    ax.text(75, 48, "flow direction", ha="center", va="bottom", fontsize=11, color=INK2)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("oxygen C (µM)")
    ax.set_ylim(0, 52)
    ax.set_title("Linear uptake with flow (exact solutions)", loc="left")
    ax.legend(loc="lower left")
    ax = axs[1]
    Pes = np.linspace(0, 20, 201)
    pos = [bvp.exact_linear_min(L_BASE, v=P * bvp.D / L_BASE)[0] / L_BASE for P in Pes]
    ax.axvspan(0, 0.15, color="#cde2fb", lw=0)
    ax.annotate("measured interstitial flow\n(0.1–2 µm/s): Pe ≤ 0.15", (0.15, 0.52), xytext=(4.0, 0.54),
                fontsize=11, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.plot(Pes, pos, color=RAMP[3])
    ax.axhline(0.5, color=MUTED, ls=":", lw=1.2)
    ax.set_xlabel("Péclet number Pe = vL/D  (flow vs. diffusion)")
    ax.set_ylabel("position of the minimum, x*/L")
    ax.set_title("The minimum moves downstream", loc="left")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlim(0, 20)
    save(fig, "fig8_transport.png")


# ---------------- what goes wrong numerically: oscillations, shooting error, Newton ----------------
def numerics():
    report("== Numerical lessons")
    # strong flow on a coarse grid, where central differences oscillate (cell Peclet number > 1)
    Pe, Da, N = 200.0, 2.0, 40
    v = Pe * bvp.D / L_BASE
    k = Da * v / L_BASE
    xe = np.linspace(0, L_BASE, 2001)
    ce = bvp.exact_linear(xe, L_BASE, v=v, k=k)
    xc, cc, _ = bvp.solve_fd(L_BASE, N=N, v=v, k=k)
    xu, cu, _ = bvp.solve_fd(L_BASE, N=N, v=v, k=k, upwind=True)
    hcell = v * (L_BASE / N) / (2 * bvp.D)
    report("  oscillation demo (Pe = %g, N = %d, cell Peclet h v/(2D) = %.2f): exact min %.3f, central min %.3f, upwind min %.3f"
           % (Pe, N, hcell, ce.min(), cc.min(), cu.min()))
    # shooting error against Pe, with finite differences for comparison
    Pes = [0, 5, 10, 15, 20, 25, 30, 35, 40]
    e_shoot, e_fd = [], []
    for P in Pes:
        vv = P * bvp.D / L_BASE
        s = bvp.shoot_linear(L_BASE, v=vv, **LIN)
        p = bvp.shoot(s, L_BASE, v=vv, path=True, **LIN)
        xs = np.linspace(0, L_BASE, len(p))
        e_shoot.append(np.max(np.abs(p - bvp.exact_linear(xs, L_BASE, v=vv))))
        x, C, _ = bvp.solve_fd(L_BASE, v=vv, **LIN)
        e_fd.append(np.max(np.abs(C - bvp.exact_linear(x, L_BASE, v=vv))))
    report("  shooting max error vs Pe: " + ", ".join("Pe %g: %.1e" % (P, e) for P, e in zip(Pes, e_shoot)))
    report("  finite differences (N = 400) max error vs Pe: " + ", ".join("%.1e" % e for e in e_fd))
    # Newton at L = 300, where the middle of the tissue almost runs out of oxygen: plain vs. step halving
    _, _, plain = bvp.solve_fd(300.0, damped=False, maxit=60, **MM)
    _, Cd, damp = bvp.solve_fd(300.0, **MM)
    report("  Newton, MM with L = 300 um: plain converged = %s after %d its; damped converged = %s in %d its (%d halvings), min C = %.4f"
           % (plain["converged"], plain["iterations"], damp["converged"], damp["iterations"], damp["halvings"], Cd.min()))

    # the three panels, drawn together in fig9 and one at a time in fig9a, fig9b, fig9c
    def panel_wiggles(ax):
        ax.plot(xe / L_BASE, ce / bvp.C0, color=INK, lw=1.4, label="exact")
        ax.plot(xc / L_BASE, cc / bvp.C0, "o-", color=ORANGE, lw=1.6, ms=5, label="central differences")
        ax.plot(xu / L_BASE, cu / bvp.C0, "s-", color=BLUE, lw=1.6, ms=4.5, label="upwind differences")
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xlabel("x / L")
        ax.set_ylabel("C / C$_0$")
        ax.set_title("Strong flow, coarse grid (h v/2D = 2.5)", loc="left")
        ax.legend(loc="upper center", fontsize=10.5)

    def panel_shooting(ax):
        ax.semilogy(Pes, e_shoot, "o-", color=ORANGE, label="shooting (RK4)", mec="white", mew=1.2)
        ax.semilogy(Pes, e_fd, "s-", color=BLUE, label="finite differences", mec="white", mew=1.2)
        ax.axhline(bvp.C0, color=MUTED, ls="--", lw=1)
        ax.text(0, bvp.C0 * 2, "error as big as $C_0$", fontsize=10.5, color=INK2)
        ax.set_xlabel("Péclet number Pe")
        ax.set_ylabel("max error (µM)")
        ax.set_title("Shooting loses accuracy like e$^{Pe}$", loc="left")
        ax.set_ylim(1e-14, 1e4)
        ax.legend(loc="lower right", fontsize=10.5)

    def panel_newton(ax):
        ax.semilogy(range(len(plain["residuals"])), plain["residuals"], "-", color=ORANGE, lw=1.6, label="plain Newton")
        ax.semilogy(range(len(damp["residuals"])), damp["residuals"], "-", color=BLUE, lw=1.8, label="Newton with step halving")
        ax.set_xlabel("iteration")
        ax.set_ylabel("residual (max norm)")
        ax.set_title("Starving tissue (L = 300 µm)", loc="left")
        ax.legend(loc="lower left", fontsize=10.5)

    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.4))
    panel_wiggles(axs[0]); panel_shooting(axs[1]); panel_newton(axs[2])
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig9_numerics.png")
    for fn, name in [(panel_wiggles, "fig9a_oscillations.png"), (panel_shooting, "fig9b_shooting_error.png"),
                     (panel_newton, "fig9c_newton_damping.png")]:
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        fn(ax)
        save(fig, name)


# ---------------- run everything ----------------
if __name__ == "__main__":
    report("MATH 685 final project results  (D = %g um^2/s, C0 = %g uM, Vmax = %g uM/s, Km = %g uM, "
           "k (matched) = %.4f 1/s, cutoff = %.1f uM)" % (bvp.D, bvp.C0, bvp.VMAX, bvp.KM, bvp.K_MATCH, C_CRIT))
    fig_setup()
    fig_uptake()
    verification()
    fig_shooting()
    mechanisms()
    parameters()
    spacing()
    transport()
    numerics()
    report("runtime %.1f s" % (time.time() - t_start))
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
