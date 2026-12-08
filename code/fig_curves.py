"""Figure 2 (paper/figures/error_curves.{pdf,svg,png}) drawn directly from the raw
per-step errors in results/raw/seed*.npz (Moving MNIST, confirmatory runs).
Curve = mean over 200 streams x 5 seeds, centred 5-step moving average (display only).
solid lines in distinct colours. Also prints the segment means so that they
can be checked against Table 4 (systems.tex) and writes results/fig_curves_check.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = json.load(open(f"{ROOT}/code/config.json"))
tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
R = [np.load(f"{ROOT}/results/raw/seed{s}.npz") for s in range(5)]

STY = {  # solid lines only, one clearly different colour per method
    "frozen": ("Frozen", "#7f7f7f", "-", 0.9),
    "always": ("Always-adapt", "#1f5fbf", "-", 0.9),
    "cusum": ("CUSUM gate + memory", "#2ca02c", "-", 0.9),
    "adwin": (r"ADWIN gate + memory (grid $\delta$)", "#9467bd", "-", 0.9),
    "gate_nomem": ("Conformal gate, no memory", "#ff9f1c", "-", 0.9),
    "gate": ("Conformal gate + memory (ours)", "#d62728", "-", 1.5),
}


def curves(alpha):
    out = {}
    for m in STY:
        key = f"sys_{m}_err" if m in ("frozen", "always") else f"a{alpha}_sys_{m}_err"
        out[m] = np.mean([r[key].mean(0) for r in R], 0)          # mean over streams, then seeds
    return out


def smooth(c):
    return np.array([c[max(0, j - 2):j + 3].mean() for j in range(len(c))])


plt.rcParams.update({"font.size": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.75), sharey=True)
check = {}
for ax, alpha in zip(axes, cfg["alphas"]):
    cur = curves(alpha)
    T = len(cur["frozen"])
    for (a, b), fc, lab in [((0, tau), "#f2f2f2", "A"), ((tau, tau2), "#fdebd3", "B (force)"),
                            ((tau2, T), "#f2f2f2", "A (return)")]:
        ax.axvspan(a, b, color=fc, lw=0, zorder=0)
        ax.text((a + b) / 2, 0.425, lab, ha="center", va="top", fontsize=5.5)
    for m, (lab, col, ls, lw) in STY.items():
        ax.plot(smooth(cur[m]), color=col, ls=ls, lw=lw, label=lab, zorder=3 if m == "gate" else 2)
    ax.set_title(rf"$\alpha={alpha}$", fontsize=6.5, pad=2)
    ax.set_xlabel("step")
    ax.set_xlim(0, T)
    ax.set_ylim(0.14, 0.43)
    check[f"a{alpha}"] = {m: {"A1": float(c[:tau].mean()), "B": float(c[tau:tau2].mean()),
                              "A2": float(c[tau2:].mean())} for m, c in cur.items()}
axes[0].set_ylabel("latent prediction error (MSE)")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=5.5, frameon=False, loc="lower center", ncol=3, handlelength=2.6, columnspacing=1.2, labelspacing=0.3)
fig.tight_layout(rect=(0, 0.19, 1, 1), pad=0.2, w_pad=0.6)
for ext in ["pdf", "svg"]:
    fig.savefig(f"{ROOT}/paper/figures/error_curves.{ext}")
fig.savefig(f"{ROOT}/paper/figures/error_curves.png", dpi=300)
json.dump(check, open(f"{ROOT}/results/fig_curves_check.json", "w"), indent=1)
for a, v in check.items():
    for m, s in v.items():
        print(a, f"{m:11s}", " ".join(f"{k}={x:.4f}" for k, x in s.items()))
