# MATH 685 Final Project: the figures for the ten-slide talk.
# Run from this folder:   python make_talk_figures.py
# Each figure is drawn at the size it has on the slide, so its fonts are true point sizes.

import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, FancyBboxPatch

import bvp
from make_figures import MM, LIN, COMB, mix, C_CRIT, L_BASE, FIG, BLUE, ORANGE, AQUA, RED, INK, INK2, \
    MUTED, GRID, AXIS, MODEL_COLORS

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.titleweight": "bold", "savefig.dpi": 260, "savefig.bbox": "standard",
    "lines.linewidth": 2.2,
})

R0 = bvp.VMAX * bvp.C0 / (bvp.KM + bvp.C0)                 # uptake at the capillary, same for every law
LAM = math.sqrt(R0 / (bvp.D * bvp.C0))                     # lambda of Theorem 3
L_LOW = math.sqrt(8 * bvp.D * (bvp.C0 - C_CRIT) / R0)      # lower end of the L_max bracket
L_HIGH = 2 / LAM * math.acosh(bvp.C0 / C_CRIT)             # upper end of the L_max bracket
OXY = LinearSegmentedColormap.from_list("oxygen", ["#12294a", "#1c5cab", "#5598e7", "#cfe4fb"])
HYPOXIC_EDGE = "#e34948"


def solve(L, m, N=800):
    x, C, info = bvp.solve_fd(L, N=N, damped=False, start="zero", **m)
    assert info["converged"]
    return x, C


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), facecolor="white")
    plt.close(fig)


def size(w_pt, h_pt):
    return (w_pt / 72.0, h_pt / 72.0)


# ------------------------------------------------------------------- the tissue picture
def draw_tissue(ax, L, y0, height, m=MM, pitch=10.4, seed=3):
    """A strip of cells between two capillaries, each cell colored by the oxygen where it sits."""
    x, C = solve(L, m)
    rng = np.random.default_rng(seed)
    rows = int(round(height / (pitch * 0.88)))
    dy = height / rows
    patches, colors, flags = [], [], []
    norm = Normalize(0, bvp.C0)
    for r in range(rows):
        shift = 0.0 if r % 2 == 0 else pitch / 2
        n = int((L - 5.0) / pitch)
        start = -(n - 1) * pitch / 2 + shift - pitch / 4
        for i in range(n):
            cx = start + i * pitch + rng.uniform(-0.45, 0.45)
            if abs(cx) > L / 2 - 6.2:
                continue
            cy = y0 + dy * (r + 0.5) + rng.uniform(-0.4, 0.4)
            c = float(np.interp(cx + L / 2, x, C))
            patches.append(Circle((cx, cy), pitch * 0.44))
            colors.append(OXY(norm(c)))
            flags.append(c < C_CRIT)
    edge = [HYPOXIC_EDGE if f else "white" for f in flags]
    widths = [1.15 if f else 0.3 for f in flags]
    ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor=edge, linewidths=widths, zorder=3))
    for xc in (-L / 2 - 2.5, L / 2 + 2.5):
        ax.add_patch(FancyBboxPatch((xc - 3.2, y0 - 1.5), 6.4, height + 3, boxstyle="round,pad=0,rounding_size=2.6",
                                    fc=RED, ec="none", zorder=4))
    frac = float(np.mean(C < C_CRIT))
    return float(C.min()), frac


def fig_hook():
    fig = plt.figure(figsize=size(560, 352))
    ax = fig.add_axes([0.0, 0.085, 1.0, 0.915])
    spacings = [120.0, L_LOW + (bvp.max_spacing(C_CRIT, **MM)[0] - L_LOW), 250.0]
    H, gap = 31.0, 25.0
    out = []
    for i, L in enumerate(spacings):
        y = (2 - i) * (H + gap)
        cm, frac = draw_tissue(ax, L, y, H, seed=4 + i)
        out.append((L, cm, frac))
        if i == 0:
            note = "every cell is safe"
        elif i == 1:
            note = "the middle just reaches the cutoff"
        else:
            note = "%.0f%% of the tissue is below the cutoff" % (100 * frac)
        ax.text(-L / 2 - 6, y + H + 4.6, "%.0f µm apart" % L, fontsize=13.5, fontweight="bold", color=INK, ha="left", va="bottom")
        ax.text(L / 2 + 6, y + H + 4.6, note, fontsize=12.5, color=RED if i == 2 else INK2,
                fontweight="bold" if i == 2 else "normal", ha="right", va="bottom")
    ax.set_xlim(-136, 136)
    ax.set_ylim(-3, 2 * (H + gap) + H + 22)
    ax.set_aspect("equal", adjustable="box", anchor="N")
    ax.axis("off")

    # legend along the bottom: capillary, oxygen scale, hypoxic cell
    leg = fig.add_axes([0.0, 0.0, 1.0, 0.075])
    leg.set_xlim(0, 560)
    leg.set_ylim(0, 26)
    leg.axis("off")
    leg.add_patch(FancyBboxPatch((6, 6), 7, 15, boxstyle="round,pad=0,rounding_size=2.5", fc=RED, ec="none"))
    leg.text(18, 13.5, "capillary", va="center", fontsize=11.5, color=INK2)
    leg.text(100, 13.5, "oxygen:  low", va="center", fontsize=11.5, color=INK2)
    leg.imshow(np.linspace(0, 1, 200)[None, :], extent=(178, 268, 8, 19), cmap=OXY, aspect="auto")
    leg.set_xlim(0, 560)
    leg.set_ylim(0, 26)
    leg.text(274, 13.5, "high", va="center", fontsize=11.5, color=INK2)
    leg.add_patch(Circle((352, 13.5), 7, fc=OXY(0.12), ec=HYPOXIC_EDGE, lw=1.4))
    leg.text(364, 13.5, "below 10 mmHg (hypoxic)", va="center", fontsize=11.5, color=INK2)
    save(fig, "talk_hook.png")
    return out


def fig_banner():
    fig = plt.figure(figsize=size(880, 96))
    ax = fig.add_axes([0, 0, 1, 1])
    draw_tissue(ax, 250.0, 0, 26.0, pitch=8.2, seed=11)
    ax.set_xlim(-132, 132)
    ax.set_ylim(-2.5, 28.5)
    ax.axis("off")
    save(fig, "talk_banner.png")


# ------------------------------------------------------------------- slide 5: trapping the uptake law
def fig_trap():
    fig, ax = plt.subplots(figsize=size(392, 318))
    c = np.linspace(0, bvp.C0, 500)
    ax.fill_between(c, R0 * c / bvp.C0, R0, color="#EDECE6", lw=0, zorder=0)
    ax.plot([0, bvp.C0], [R0, R0], color=INK, ls="--", lw=1.8)
    ax.plot(c, bvp.uptake(c, **{k: v for k, v in MM.items()}, Km=bvp.KM), color=BLUE)
    ax.plot(c, bvp.uptake(c, **{k: v for k, v in COMB.items()}, Km=bvp.KM), color=ORANGE)
    ax.plot(c, bvp.uptake(c, **{k: v for k, v in LIN.items()}, Km=bvp.KM), color=AQUA)
    ax.plot([bvp.C0], [R0], "o", color=INK, ms=7.5, mec="white", mew=1.3, zorder=6)
    ax.text(1.5, R0 + 0.65, "ceiling: constant uptake $R_0$", fontsize=11.5, color=INK, va="bottom")
    ax.text(12.5, 20.9, "Michaelis–Menten", fontsize=11.5, color="#1c5cab", fontweight="bold", va="center")
    ax.text(21.5, 16.2, "combined", fontsize=11.5, color="#c4501f", fontweight="bold", va="center")
    ax.text(26.5, 9.8, "chord: linear", fontsize=11.5, color="#11805a", fontweight="bold", va="center")
    ax.set_xlim(0, 52)
    ax.set_ylim(0, 29)
    ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.set_xticklabels(["0", "10", "20", "30", "40", "$C_0$ = 50"])
    ax.set_xlabel("oxygen C (µM)")
    ax.set_ylabel("uptake rate R(C) (µM/s)")
    ax.grid(False)
    fig.subplots_adjust(left=0.135, right=0.975, top=0.975, bottom=0.145)
    save(fig, "talk_trap.png")


# ------------------------------------------------------------------- slide 6: the proven bounds
def fig_bounds():
    fig, ax = plt.subplots(figsize=size(404, 330))
    Ls = np.linspace(2, 320, 160)
    upper = bvp.C0 / np.cosh(LAM * Ls / 2)
    lower = bvp.C0 - R0 * Ls ** 2 / (8 * bvp.D)
    ax.fill_between(Ls, np.maximum(lower, 0), upper, color="#EDECE6", lw=0, zorder=0)
    ax.plot(Ls, upper, color=AQUA, label="linear = upper bound")
    ax.plot(Ls, [bvp.minimum(*solve(L, COMB, 400))[1] for L in Ls], color=ORANGE, label="combined")
    ax.plot(Ls, [bvp.minimum(*solve(L, MM, 400))[1] for L in Ls], color=BLUE, label="Michaelis–Menten")
    keep = lower > 0
    ax.plot(Ls[keep], lower[keep], color=INK, ls="--", lw=1.7, label="lower bound")
    ax.axhline(C_CRIT, color=RED, ls="--", lw=1.4)
    ax.text(316, C_CRIT + 0.8, "cutoff 13.4 µM", color=RED, ha="right", va="bottom", fontsize=11, fontweight="bold")
    for m, col in ((MM, BLUE), (COMB, ORANGE), (LIN, AQUA)):
        Lm = bvp.max_spacing(C_CRIT, **m)[0]
        ax.plot([Lm], [C_CRIT], "o", color=col, ms=8.5, mec="white", mew=1.4, zorder=6)
    ax.legend(loc="upper right", fontsize=11, handlelength=2.0, labelspacing=0.35)
    ax.set_xlim(0, 320)
    ax.set_ylim(0, 52)
    ax.set_xlabel("capillary spacing L (µm)")
    ax.set_ylabel("minimum oxygen $C_{min}$ (µM)")
    ax.grid(False)
    fig.subplots_adjust(left=0.125, right=0.98, top=0.975, bottom=0.14)
    save(fig, "talk_bounds.png")


# ------------------------------------------------------------------- slide 7: foundation results
def fig_foundations():
    fig, axs = plt.subplots(1, 2, figsize=size(520, 268))
    ax = axs[0]
    Ns = np.array([25, 50, 100, 200, 400])
    hs = L_BASE / Ns
    for Pe, col, lab in ((0.0, BLUE, "no flow"), (5.0, ORANGE, "with flow")):
        v = Pe * bvp.D / L_BASE
        err = []
        for N in Ns:
            x, C, _ = bvp.solve_fd(L_BASE, N=int(N), v=v, **LIN)
            err.append(np.max(np.abs(C - bvp.exact_linear(x, L_BASE, v=v))))
        ax.loglog(hs, err, "o-", color=col, label=lab, mec="white", mew=1.0, ms=6.5)
        if Pe == 0:
            ax.loglog(hs, 0.42 * err[0] * (hs / hs[0]) ** 2, "--", color=MUTED, lw=1.3)
            ax.text(hs[2] * 1.03, 0.42 * err[2] * 0.62, "slope 2", color=INK2, fontsize=11, ha="left", va="top")
    ax.set_xticks([0.5, 1, 2, 4])
    ax.set_xticklabels(["0.5", "1", "2", "4"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("grid spacing h (µm)")
    ax.set_ylabel("max error (µM)")
    ax.set_title("FD is second order", loc="left", fontsize=12.5)
    ax.legend(loc="upper left", fontsize=10.5, handlelength=1.6, borderaxespad=0.2)
    ax.grid(True, which="major", color=GRID, lw=0.7)

    ax = axs[1]
    _, _, plain = bvp.solve_fd(300.0, damped=False, maxit=60, **MM)
    _, _, damp = bvp.solve_fd(300.0, **MM)
    _, _, zero = bvp.solve_fd(300.0, damped=False, start="zero", **MM)
    ax.semilogy(plain["residuals"], color=MUTED, lw=1.5)
    ax.semilogy(damp["residuals"], color=ORANGE, lw=1.9)
    ax.semilogy(zero["residuals"], "o-", color=BLUE, lw=2.2, ms=4.5, mec="white", mew=0.6)
    ax.text(10.5, 1e-7, "start at 0:\n%d iterations" % zero["iterations"], color="#1c5cab", fontsize=11, fontweight="bold", va="center")
    ax.text(54, 8e-3, "start at $C_0$, damped:\n%d iterations" % damp["iterations"], color="#c4501f", fontsize=10.5, fontweight="bold", va="top", ha="right")
    ax.text(64, 1.6e3, "plain Newton never converges", color=INK2, fontsize=10.5, ha="right", va="bottom")
    ax.set_xlim(0, 66)
    ax.set_ylim(1e-11, 1e6)
    ax.set_yticks([1e-10, 1e-6, 1e-2, 1e2])
    ax.set_xlabel("Newton iteration")
    ax.set_ylabel("residual")
    ax.set_title("Starving tissue, L = 300 µm", loc="left", fontsize=12.5)
    ax.grid(True, which="major", color=GRID, lw=0.7)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.905, bottom=0.165, wspace=0.31)
    save(fig, "talk_foundations.png")
    return plain, damp, zero


# ------------------------------------------------------------------- slide 8: the answers
def fig_q12():
    fig, ax = plt.subplots(figsize=size(288, 236))
    labels = ("Michaelis–Menten", "combined", "linear")
    dark = ("#1c5cab", "#c4501f", "#11805a")
    for (name, m), col, lab, dk in zip((("MM", MM), ("C", COMB), ("L", LIN)), MODEL_COLORS, labels, dark):
        x, C = solve(L_BASE, m)
        xm, cm = bvp.minimum(x, C)
        ax.plot(x, C, color=col)
        ax.plot([xm], [cm], "o", color=col, ms=6.5, mec="white", mew=1.0, zorder=5)
        ax.text(75, {"linear": 50.5, "combined": 45.6, "Michaelis–Menten": 40.7}[lab], "%s  %.1f µM" % (lab, cm),
                color=dk, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=6)
    ax.axhline(C_CRIT, color=RED, ls="--", lw=1.2)
    ax.text(75, C_CRIT - 1.1, "cutoff 13.4 µM", ha="center", color=RED, fontsize=10.5, fontweight="bold", va="top")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 54)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel("position x (µm)")
    ax.set_ylabel("oxygen C (µM)")
    ax.grid(False)
    fig.subplots_adjust(left=0.15, right=0.945, top=0.975, bottom=0.185)
    save(fig, "talk_q12.png")


def fig_q3():
    base = bvp.cmin(L_BASE, **COMB)
    rows = []
    for name, lab in (("Km", "$K_m$"), ("k", "k"), ("Vmax", "$V_{max}$"), ("D", "D"), ("L", "L")):
        vals = []
        for f in (0.5, 2.0):
            kw, L = dict(COMB), L_BASE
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
        rows.append((lab, vals[0], vals[1]))
    fig, ax = plt.subplots(figsize=size(288, 236))
    for y, (lab, half, dbl) in enumerate(rows):
        ax.plot([half, dbl], [y, y], color=AXIS, lw=3.2, solid_capstyle="round", zorder=1)
        ax.plot([half], [y], "o", color=BLUE, ms=8.5, mec="white", mew=1.1, zorder=3)
        ax.plot([dbl], [y], "o", color=ORANGE, ms=8.5, mec="white", mew=1.1, zorder=3)
    ax.axvline(base, color=INK, lw=1.1, zorder=0)
    ax.text(base + 0.6, 4.56, "baseline", fontsize=10, color=INK2, ha="left", va="center")
    ax.plot([33.6], [0.62], "o", color=BLUE, ms=7.5, mec="white", mew=0.8)
    ax.text(35.6, 0.62, "halved", fontsize=10.5, color=INK2, va="center")
    ax.plot([33.6], [0.04], "o", color=ORANGE, ms=7.5, mec="white", mew=0.8)
    ax.text(35.6, 0.04, "doubled", fontsize=10.5, color=INK2, va="center")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=12)
    ax.set_ylim(-0.5, 4.85)
    ax.set_xlim(-2, 46)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("$C_{min}$ (µM)")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.135, right=0.975, top=0.975, bottom=0.185)
    save(fig, "talk_q3.png")


def fig_q4():
    th = np.linspace(0, 1, 21)
    Lm = [bvp.max_spacing(C_CRIT, **mix(t))[0] for t in th]
    fig, ax = plt.subplots(figsize=size(288, 236))
    ax.axhspan(L_LOW, L_HIGH, color="#EDECE6", lw=0, zorder=0)
    ax.axhline(L_LOW, color=INK, ls="--", lw=1.2)
    ax.axhline(L_HIGH, color=INK, ls="--", lw=1.2)
    ax.plot(th, Lm, color=INK2, lw=2.0)
    # The curve rises to the right, so labels sit above and to the left of it.
    for t, col, ha, dx, va, dy in ((0.0, BLUE, "left", -3, "bottom", 21), (0.5, ORANGE, "right", -5, "bottom", 7), (1.0, AQUA, "right", -22, "top", -5)):
        i = int(round(t * 20))
        ax.plot([t], [Lm[i]], "o", color=col, ms=9, mec="white", mew=1.3, zorder=5, clip_on=False)
        ax.annotate("%.0f µm" % Lm[i], (t, Lm[i]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va=va, fontsize=11, fontweight="bold", color=INK)
    ax.text(0.5, L_HIGH + 4, "Theorem 3 upper bound  %.0f" % L_HIGH, fontsize=10, color=INK2, ha="center", va="bottom")
    ax.text(0.97, L_LOW + 4, "lower bound  %.0f" % L_LOW, fontsize=10, color=INK2, ha="right", va="bottom")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(135, 280)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["all MM", "50/50", "all linear"])
    ax.set_ylabel("largest safe spacing (µm)")
    ax.grid(False)
    fig.subplots_adjust(left=0.175, right=0.925, top=0.975, bottom=0.125)
    save(fig, "talk_q4.png")


if __name__ == "__main__":
    hook = fig_hook()
    fig_banner()
    fig_trap()
    fig_bounds()
    plain, damp, zero = fig_foundations()
    fig_q12()
    fig_q3()
    fig_q4()
    for L, cm, frac in hook:
        print("hook: L = %.1f um, C_min = %.2f uM, share of tissue below the cutoff = %.1f%%" % (L, cm, 100 * frac))
    print("Theorem 3 bracket: %.1f to %.1f um" % (L_LOW, L_HIGH))
    print("Newton at L = 300: plain converged %s, damped %d its, from zero %d its" % (
        plain["converged"], damp["iterations"], zero["iterations"]))
