"""Figure 1 (paper/figures/pipeline.{pdf,svg,png}): the pipeline as implemented in
stream_eval.calibrate / run_system, drawn in two lanes (offline calibration, online
inference). Drawn at the LNCS text width (4.8 in) so that 6 pt text stays 6 pt.
Okabe-Ito-derived colours; every component is also identified by its text."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FROZEN, OURS, EDGE = "#e6e6e6", "#f3d9a4", "#333333"   # grey: unchanged; orange tint: proposed
LANE_C, LANE_I = "#eaf2fa", "#f7f7f7"
FS = 6.0
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

fig, ax = plt.subplots(figsize=(4.8, 1.95))
ax.set_xlim(0, 100)
ax.set_ylim(0, 41)
ax.axis("off")


def box(x, y, w, h, text, fc=FROZEN):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9",
                                fc=fc, ec=EDGE, lw=0.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.2)


def arrow(p0, p1, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=5.5, lw=0.55,
                                 color=EDGE, linestyle=ls, shrinkA=0.5, shrinkB=0.5))


def label(x, y, t, ha="center"):
    ax.text(x, y, t, ha=ha, va="center", fontsize=FS - 0.5)


# ---- lanes
ax.add_patch(Rectangle((0, 27.6), 100, 13.4, fc=LANE_C, ec="none"))
ax.add_patch(Rectangle((0, 0), 100, 27.0, fc=LANE_I, ec="none"))
ax.text(0.8, 39.4, "Calibration (offline, once per model and $\\alpha$)", fontsize=FS,
        weight="bold", va="center")
ax.text(0.8, 25.4, "Inference (online, each step $t\\geq R$)", fontsize=FS, weight="bold",
        va="center")

# ---- calibration lane
box(1, 28.8, 19, 8, "$n$ base-regime\ncalibration\nstreams")
box(24, 28.8, 25, 8, "frozen base model:\n$x_t$ = log surprise minus\nown median over $t<R$")
box(53, 28.8, 22, 8, "one value per stream:\n$M_j=m_{\\tau_j}$,\n$\\tau_j$ uniform in $[R,T)$", fc=OURS)
box(79, 28.8, 20, 8, "$q=M_{(\\lceil(n+1)(1-\\alpha)\\rceil)}$\n($k=3$); $q_1$: same\nwith $k=1$", fc=OURS)
arrow((20.3, 32.8), (23.7, 32.8))
arrow((49.3, 32.8), (52.7, 32.8))
arrow((75.3, 32.8), (78.7, 32.8))

# ---- inference lane
box(1, 9.5, 19, 10, "frame $o_{t+1}$;\nencoder + trunk\n(frozen, shared)")
box(24, 14.2, 25, 8, "base tail (frozen),\nalways scored:\n$s_t\\to x_t\\to m_t$")
box(24, 1.2, 25, 9.8, "adapted tail copy:\n$B$ Adam steps on last $W$;\nre-adapt on own $m_t>q$", fc=OURS)
box(53, 14.2, 22, 8, "gate: $m_t>q$\n(base active)", fc=OURS)
box(53, 1.2, 22, 9.8, "revert: base $x\\leq q_1$\nfor $k_r$ steps and not\nworse than the copy", fc=OURS)
arrow((20.3, 16.5), (23.7, 18))
arrow((20.3, 12.5), (23.7, 7))
arrow((49.3, 18.2), (52.7, 18.2))
arrow((60, 13.9), (49.4, 9.8))
label(63.5, 12.6, "open: burst", ha="left")
arrow((49.3, 6.1), (52.7, 6.1))
ax.text(79, 16.5, "active model\n(base or copy)\npredicts $\\hat z_{t+1}$;\nerror logged\nbefore update",
        fontsize=FS - 0.5, va="center", linespacing=1.2)
# thresholds from calibration to inference
arrow((82, 28.5), (69, 22.6))
label(78.2, 24.6, "$q$")
ax.plot([97, 97, 76], [28.5, 6.1, 6.1], color=EDGE, lw=0.55)
arrow((77.5, 6.1), (75.4, 6.1))
label(95.5, 8.2, "$q_1$")

fig.subplots_adjust(0, 0, 1, 1)
os.makedirs(f"{ROOT}/paper/figures", exist_ok=True)
for ext in ["pdf", "svg"]:
    fig.savefig(f"{ROOT}/paper/figures/pipeline.{ext}")
fig.savefig(f"{ROOT}/paper/figures/pipeline.png", dpi=300)
