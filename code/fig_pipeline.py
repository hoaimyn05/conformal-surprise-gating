"""Figure 1 (paper/figures/pipeline.{pdf,png}): the pipeline as implemented in
stream_eval.calibrate / run_system. Drawn at the LNCS text width (4.8 in) so that text
keeps its size in print. Pastel group panels, light box borders, orthogonal arrows only;
orange boxes are the components proposed here."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
FS, FST = 6.8, 7.4
WHITE, WEDGE = "#ffffff", "#9fbad6"
OURS, OEDGE = "#f8d5c2", "#e3a183"
PANELS = {"blue": ("#eaf2fb", "#c8dcef"), "teal": ("#e5f3f3", "#bddfdf"), "yellow": ("#fff7e3", "#f2dca4")}
ARROW = "#222222"

W, H = 4.8, 2.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def panel(x0, y0, x1, y1, kind, title, tx=None):
    fc, ec = PANELS[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(tx if tx is not None else x0 + 0.08, y1 - 0.06, title, ha="left", va="top", fontsize=FST, color="#1d2b3a")


def box(x0, x1, yc, h, text, ours=False):
    fc, ec = (OURS, OEDGE) if ours else (WHITE, WEDGE)
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=fc, ec=ec, lw=0.7))
    ax.text((x0 + x1) / 2, yc, text, ha="center", va="center", fontsize=FS, linespacing=1.15, color="#111111")


def path(pts, label=None, lpos=None, ha="left"):
    xs, ys = zip(*pts)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=ARROW, lw=0.8, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, fontsize=FS, ha=ha, va="center", color="#111111")


# ---------------------------------------------------------------- offline calibration
panel(0.04, 1.93, 4.76, 2.71, "blue", "Offline calibration")
yc, h = 2.24, 0.40
box(0.14, 1.12, yc, h, "Base-regime\ncalibration streams")
box(1.32, 2.36, yc, h, "Frozen model,\nsurprise $x_t$")
box(2.56, 3.48, yc, h, "One value\nper stream", ours=True)
box(3.68, 4.66, yc, h, "Conformal\nthresholds $q$, $q_1$", ours=True)
for a, b in [(1.12, 1.32), (2.36, 2.56), (3.48, 3.68)]:
    path([(a, yc), (b, yc)])

# ---------------------------------------------------------------- online inference
panel(0.04, 0.36, 3.28, 1.80, "teal", "Online inference")
panel(3.38, 0.36, 4.76, 1.80, "yellow", "Regime memory")
yt, yb, hb = 1.30, 0.70, 0.40
box(0.14, 0.98, 1.00, 0.56, "Frame $o_{t+1}$,\nencoder and\ntrunk (frozen)")
box(1.18, 2.08, yt, hb, "Base tail,\nalways scored")
box(2.28, 3.18, yt, hb, "Persistence gate\n$m_t>q$", ours=True)
box(1.18, 2.08, yb, hb, "Re-adaptation test\non the copy", ours=True)
box(2.28, 3.18, yb, hb, "Adapted tail copy,\n$B$ steps on last $W$", ours=True)
box(3.48, 4.66, yt, hb, "Revert: base $x_t\\leq q_1$\nfor $k_r$ steps", ours=True)
box(3.48, 4.66, yb, hb, "Active model\npredicts $\\hat z_{t+1}$")
# frame -> base tail and -> re-adaptation test (orthogonal split)
path([(0.98, 1.00), (1.08, 1.00), (1.08, yt), (1.18, yt)])
path([(1.08, 1.00), (1.08, yb), (1.18, yb)])
path([(2.08, yt), (2.28, yt)])
path([(2.08, yb), (2.28, yb)])
path([(2.73, yt - hb / 2), (2.73, yb + hb / 2)], "open", (2.77, (yt + yb) / 2))
path([(3.18, yt), (3.48, yt)])
path([(3.18, yb), (3.48, yb)])
path([(4.07, yt - hb / 2), (4.07, yb + hb / 2)], "base active", (4.11, (yt + yb) / 2))
# thresholds -> gate (q) and -> revert rule (q1)
path([(3.90, yc - h / 2), (3.90, 1.87), (2.73, 1.87), (2.73, yt + hb / 2)], "$q$", (2.78, 1.62))
path([(4.44, yc - h / 2), (4.44, yt + hb / 2)], "$q_1$", (4.49, 1.62))

# ---------------------------------------------------------------- legend
for x, ours, lab in [(1.05, False, "Existing component"), (2.75, True, "Proposed component")]:
    fc, ec = (OURS, OEDGE) if ours else (WHITE, WEDGE)
    ax.add_patch(FancyBboxPatch((x, 0.09), 0.30, 0.15, boxstyle="round,pad=0,rounding_size=0.03", fc=fc, ec=ec, lw=0.7))
    ax.text(x + 0.38, 0.165, lab, fontsize=FS, va="center")

for ext in ["pdf", "svg"]:
    fig.savefig(f"{ROOT}/paper/figures/pipeline.{ext}")
fig.savefig(f"{ROOT}/paper/figures/pipeline.png", dpi=300)
