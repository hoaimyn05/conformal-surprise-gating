"""Confirmatory analysis following prereg.md. Reads results/raw/seed*.npz, writes
results/summary.json, LaTeX tables in paper/tables/ and figures in paper/figures/."""
import glob, json, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/raw"
OUTP = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/paper"
cfg = json.load(open(sys.argv[3] if len(sys.argv) > 3 else f"{ROOT}/code/config.json"))
files = sorted(glob.glob(f"{RAW}/seed*.npz"))
R = [dict(np.load(f)) for f in files]
seeds = [int(os.path.basename(f)[4:-4]) for f in files]
NB = 10000
brng = np.random.default_rng(12345)
tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
G0 = cfg["g_primary"]
os.makedirs(f"{OUTP}/figures", exist_ok=True)


def savg(key, f=lambda x: x):
    """seed-average of a per-stream quantity -> [n_streams]"""
    return np.mean([f(r[key]) for r in R], 0)


def boot(fn, *arrs):
    n = len(arrs[0])
    idx = brng.integers(0, n, size=(NB, n))
    return np.array([fn(*[a[i] for a in arrs]) for i in idx])


def ci(b):
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def wil_less(d):
    """one-sided Wilcoxon signed-rank p for H1: median(d) < 0"""
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative="less", zero_method="wilcox").pvalue)


def holm(ps):
    ps = np.asarray(ps)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    m = len(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def seg(e, a, b):
    return e[:, a:b].mean(1)


summary = dict(seeds=seeds, n_streams=int(len(R[0]["null_base_score"])), per_alpha={})
for alpha in cfg["alphas"]:
    tag = f"a{alpha}"
    S = {}
    # ---------------- H1: alarm-state rate on stationary streams
    rate = savg(f"{tag}_conf_null_rate")
    b = boot(np.mean, rate)
    lo, hi = 0.5 * alpha, 1.5 * alpha
    p1 = max((1 + (b <= lo).sum()) / (NB + 1), (1 + (b >= hi).sum()) / (NB + 1))
    S["H1"] = dict(stat=float(rate.mean()), ci=ci(b), band=[lo, hi], p=float(p1),
                   met=bool(lo <= rate.mean() <= hi))
    S["H1_detail"] = {det: dict(rate=float(savg(f"{tag}_{det}_null_rate").mean()),
                                events=float(savg(f"{tag}_{det}_null_events").mean()),
                                per_seed=[float(r[f"{tag}_{det}_null_rate"].mean()) for r in R])
                      for det in ["conf", "conf1", "cusum", "adwin"]}
    # ---------------- H2: detection delay vs CUSUM at matched false-alarm level
    dc = savg(f"{tag}_conf_g{G0}_delay")
    du = savg(f"{tag}_cusum_g{G0}_delay")
    ratio = np.median(dc) / max(np.median(du), 1e-9)
    b = boot(lambda x, y: np.median(x) / max(np.median(y), 1e-9), dc, du)
    p2 = wil_less(dc - 0.7 * du)
    S["H2"] = dict(stat=float(ratio), ci=ci(b), med_conf=float(np.median(dc)), med_cusum=float(np.median(du)),
                   p=p2, met=bool(ratio <= 0.7))
    det_tab = {}
    for g in [G0] + cfg["g_secondary"]:
        det_tab[str(g)] = {}
        for det in ["conf", "conf1", "cusum", "adwin"]:
            d = savg(f"{tag}_{det}_g{g}_delay")
            det_tab[str(g)][det] = dict(median_delay=float(np.median(d)), mean_delay=float(d.mean()),
                                        miss=float(savg(f"{tag}_{det}_g{g}_miss", lambda x: x.astype(float)).mean()),
                                        pre_rate=float(savg(f"{tag}_{det}_g{g}_pre").mean()),
                                        ci_median=ci(boot(np.median, d)))
    S["detection"] = det_tab
    # ---------------- system errors
    eF = savg("sys_frozen_err")
    eA = savg("sys_always_err")
    sysE = {"frozen": eF, "always": eA}
    for m in ["gate", "gate_nomem", "cusum", "adwin"]:
        sysE[m] = savg(f"{tag}_sys_{m}_err")
    segs = {"A1": (0, tau), "B": (tau, tau2), "A2": (tau2, eF.shape[1])}
    upd = {"frozen": np.zeros(len(eF)), "always": savg("sys_always_upd", lambda x: x.astype(float))}
    for m in ["gate", "gate_nomem", "cusum", "adwin"]:
        upd[m] = savg(f"{tag}_sys_{m}_upd", lambda x: x.astype(float))
    systab = {}
    for m, e in sysE.items():
        systab[m] = {k: float(seg(e, *v).mean()) for k, v in segs.items()}
        systab[m]["updates"] = float(upd[m].mean())
        systab[m]["A2_vs_frozen"] = float(seg(e, *segs["A2"]).mean() / seg(eF, *segs["A2"]).mean() - 1)
        systab[m]["B_ci"] = ci(boot(np.mean, seg(e, *segs["B"])))
        if m not in ("frozen", "always"):
            systab[m]["adapted_frac_A2"] = float(savg(f"{tag}_sys_{m}_mode", lambda x: x[:, tau2:].mean(1)).mean())
            systab[m]["adapted_frac_B"] = float(savg(f"{tag}_sys_{m}_mode", lambda x: x[:, tau:tau2].mean(1)).mean())
            systab[m]["adapted_frac_A1"] = float(savg(f"{tag}_sys_{m}_mode", lambda x: x[:, :tau].mean(1)).mean())
            systab[m]["n_triggers"] = float(savg(f"{tag}_sys_{m}_ntrig", lambda x: x.astype(float)).mean())
    # exploratory (not pre-registered): early return window and revert latency
    for m, e in sysE.items():
        systab[m]["A2early_vs_frozen"] = float(seg(e, tau2, tau2 + 30).mean() / seg(eF, tau2, tau2 + 30).mean() - 1)
        systab[m]["A2late_vs_frozen"] = float(seg(e, tau2 + 30, None).mean() / seg(eF, tau2 + 30, None).mean() - 1)
    for m in ["gate", "cusum", "adwin"]:
        lat = []
        for r in R:
            md = r[f"{tag}_sys_{m}_mode"][:, tau2:]
            off = (md == 0)
            lat.append(np.where(off.any(1), off.argmax(1), md.shape[1]))
        lat = np.mean(lat, 0)
        systab[m]["revert_latency_median"] = float(np.median(lat))
        systab[m]["revert_latency_mean"] = float(lat.mean())
    S["systems"] = systab
    # ---------------- H3: recovered fraction of always-adapt's gain on B
    FB, GB, AB = seg(eF, tau, tau2), seg(sysE["gate"], tau, tau2), seg(eA, tau, tau2)
    rec = (FB.mean() - GB.mean()) / (FB.mean() - AB.mean())
    b = boot(lambda f, g_, a_: (f.mean() - g_.mean()) / (f.mean() - a_.mean()), FB, GB, AB)
    p3 = wil_less(-((FB - GB) - 0.7 * (FB - AB)))
    S["H3"] = dict(stat=float(rec), ci=ci(b), p=p3, met=bool(rec >= 0.7))
    # ---------------- H4: forgetting on the return to the base regime
    FA2, GA2, AA2 = seg(eF, tau2, None), seg(sysE["gate"], tau2, None), seg(eA, tau2, None)
    fg = GA2.mean() / FA2.mean() - 1
    fa = AA2.mean() / FA2.mean() - 1
    bg = boot(lambda g_, f: g_.mean() / f.mean() - 1, GA2, FA2)
    ba = boot(lambda a_, f: a_.mean() / f.mean() - 1, AA2, FA2)
    p4 = max(wil_less(GA2 - 1.05 * FA2), wil_less(-(AA2 - 1.15 * FA2)))
    S["H4"] = dict(stat_gate=float(fg), ci_gate=ci(bg), stat_always=float(fa), ci_always=ci(ba),
                   p=p4, met=bool(fg <= 0.05 and fa >= 0.15))
    # ---------------- H5: update budget
    ur = upd["gate"].mean() / upd["always"].mean()
    b = boot(lambda g_, a_: g_.mean() / a_.mean(), upd["gate"], upd["always"])
    p5 = wil_less(upd["gate"] - 0.25 * upd["always"])
    S["H5"] = dict(stat=float(ur), ci=ci(b), p=p5, met=bool(ur <= 0.25))
    adj = holm([S[h]["p"] for h in ["H1", "H2", "H3", "H4", "H5"]])
    for h, pa in zip(["H1", "H2", "H3", "H4", "H5"], adj):
        S[h]["p_holm"] = float(pa)
        S[h]["supported"] = bool(S[h]["met"] and pa < 0.05)
    # error curves for the figure
    S["_curves"] = {m: e.mean(0).tolist() for m, e in sysE.items()}
    summary["per_alpha"][tag] = S

json.dump(summary, open(f"{RAW}/summary.json", "w"), indent=1)

# ============================================================== figures
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
COL = {"frozen": "#7f7f7f", "always": "#1f77b4", "gate": "#d62728", "gate_nomem": "#ff9896",
       "cusum": "#2ca02c", "adwin": "#9467bd"}
LAB = {"frozen": "Frozen", "always": "Always-adapt", "gate": "Conformal gate + memory (ours)",
       "gate_nomem": "Conformal gate, no memory", "cusum": "CUSUM gate + memory", "adwin": "ADWIN gate + memory"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
for ax, alpha in zip(axes, cfg["alphas"]):
    cur = summary["per_alpha"][f"a{alpha}"]["_curves"]
    for m in ["frozen", "always", "cusum", "adwin", "gate_nomem", "gate"]:
        c = np.asarray(cur[m])
        y = np.array([c[max(0, j - 2):j + 3].mean() for j in range(len(c))])
        ax.plot(y, color=COL[m], lw=1.6 if m == "gate" else 1.0, label=LAB[m])
    for t in (tau, tau2):
        ax.axvline(t, color="k", ls=":", lw=0.8)
    ax.set_title(rf"$\alpha={alpha}$")
    ax.set_xlabel("step")
axes[0].set_ylabel("latent prediction error")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, fontsize=6.5, frameon=False, loc="lower center", ncol=3)
for ax in axes:
    yl = ax.get_ylim()
    for x, s in [(tau / 2, "A"), ((tau + tau2) / 2, "B (accel.)"), ((tau2 + 360) / 2, "A (return)")]:
        ax.text(x, yl[1] * 0.97, s, ha="center", va="top", fontsize=7)
fig.tight_layout(rect=(0, 0.13, 1, 1))
fig.savefig(f"{OUTP}/figures/error_curves.pdf")
fig.savefig(f"{OUTP}/figures/error_curves.png", dpi=200)

# detection delay distributions
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=True)
for ax, alpha in zip(axes, cfg["alphas"]):
    tag = f"a{alpha}"
    data = [savg(f"{tag}_{d}_g{G0}_delay") for d in ["conf", "conf1", "cusum", "adwin"]]
    ax.boxplot(data, vert=False, labels=["Conformal (k)", "Conformal (k=1)", "CUSUM", "ADWIN"],
               showfliers=False, widths=0.6)
    ax.set_xlabel("detection delay (steps)")
    ax.set_title(rf"$\alpha={alpha}$")
fig.tight_layout()
fig.savefig(f"{OUTP}/figures/delays.pdf")
fig.savefig(f"{OUTP}/figures/delays.png", dpi=200)
print(json.dumps({k: {h: summary["per_alpha"][k][h] for h in ["H1", "H2", "H3", "H4", "H5"]}
                  for k in summary["per_alpha"]}, indent=1))

# ============================================================== LaTeX tables
os.makedirs(f"{OUTP}/tables", exist_ok=True)
A = cfg["alphas"]
PA = summary["per_alpha"]


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def verdict(h):
    if h["supported"]:
        return "supported"
    if h["met"]:
        return "met, n.s."
    return "not met"


rows = []
for h, desc, thr in [("H1", "alarm rate on stationary streams", r"$[0.5\alpha,1.5\alpha]$"),
                     ("H2", "median delay, gate / CUSUM", r"$\le 0.7$"),
                     ("H3", "recovered fraction of always-adapt gain", r"$\ge 0.7$"),
                     ("H4", "return-segment error vs frozen", r"$\le$5\% / $\ge$15\%"),
                     ("H5", "updates, gate / always", r"$\le 0.25$")]:
    cells = []
    for a in A:
        S = PA[f"a{a}"][h]
        if h == "H4":
            est = f"{100*S['stat_gate']:+.1f}\% / {100*S['stat_always']:+.1f}\%"
        elif h == "H1":
            est = f"{S['stat']:.4f} [{S['ci'][0]:.4f}, {S['ci'][1]:.4f}]"
        else:
            est = f"{S['stat']:.2f} [{S['ci'][0]:.2f}, {S['ci'][1]:.2f}]"
        cells.append(f"{est} & {fmt_p(S['p_holm'])} & {verdict(S)}")
    rows.append(f"{h} & {thr} & " + " & ".join(cells) + r" \\")
with open(f"{OUTP}/tables/hypotheses.tex", "w") as f:
    f.write("\n".join(rows) + "\n")

# detection table
rows = []
names = {"conf": "Conformal gate ($k=3$)", "conf1": "Conformal gate ($k=1$)", "cusum": r"CUSUM ($\kappa=1$)", "adwin": "ADWIN"}
for det in ["conf", "conf1", "cusum", "adwin"]:
    cells = []
    for a in A:
        S = PA[f"a{a}"]
        fa = S["H1_detail"][det]["rate"]
        d2 = S["detection"][str(G0)][det]
        cells.append(f"{fa:.4f} & {d2['median_delay']:.1f} & {100*d2['miss']:.1f}")
        for g in cfg["g_secondary"]:
            dg = S["detection"][str(g)][det]
            cells.append(f"{dg['median_delay']:.1f}")
    rows.append(f"{names[det]} & " + " & ".join(cells) + r" \\")
with open(f"{OUTP}/tables/detection.tex", "w") as f:
    f.write("\n".join(rows) + "\n")

# systems table
rows = []
sysn = {"frozen": "Frozen", "always": "Always-adapt", "gate": r"\textbf{Conformal gate + memory}",
        "gate_nomem": "Conformal gate, no memory", "cusum": "CUSUM gate + memory", "adwin": "ADWIN gate + memory"}
for m in ["frozen", "always", "gate", "gate_nomem", "cusum", "adwin"]:
    cells = []
    for a in A:
        S = PA[f"a{a}"]["systems"][m]
        F = PA[f"a{a}"]["systems"]["frozen"]
        rec = (F["B"] - S["B"]) / (F["B"] - PA[f"a{a}"]["systems"]["always"]["B"])
        cells.append(f"{S['A1']:.4f} & {S['B']:.4f} & {rec:.2f} & {100*S['A2_vs_frozen']:+.1f} & {S['updates']:.0f}")
    rows.append(f"{sysn[m]} & " + " & ".join(cells) + r" \\")
with open(f"{OUTP}/tables/systems.tex", "w") as f:
    f.write("\n".join(rows) + "\n")
print("tables written")

# ============================================================== example stream figure
try:
    info0 = json.load(open(files[0].replace(".npz", ".json")))
    r0 = R[0]
    a_ex = cfg["alphas"][-1]
    tag = f"a{a_ex}"
    Rr = cfg["hp"]["R"]
    s0 = r0["shift_base_score"]
    ls = np.log(s0 + 1e-8)
    x = ls - np.median(ls[:, :Rr], 1, keepdims=True)
    qk = info0["cal"][tag]["qk"]
    k = cfg["hp"]["k"]
    # pick the stream whose gate+memory error in B is closest to the median gain
    gain = r0["sys_frozen_err"][:, tau:tau2].mean(1) - r0[f"{tag}_sys_gate_err"][:, tau:tau2].mean(1)
    j = int(np.argsort(gain)[len(gain) // 2])
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.4), sharex=True)
    ax = axes[0]
    ax.plot(x[j], color="#555555", lw=0.8, label="relative surprise $x_t$ (base model)")
    mk = np.array([x[j, i - k + 1:i + 1].min() if i >= Rr + k - 1 else np.nan for i in range(x.shape[1])])
    ax.plot(mk, color="#d62728", lw=1.0, label=f"persistence $m_t$ ($k={k}$)")
    ax.axhline(qk, color="#d62728", ls="--", lw=0.8, label=rf"threshold $q$ ($\alpha={a_ex}$)")
    ax.axvspan(0, Rr, color="#eeeeee", lw=0)
    for t in (tau, tau2):
        ax.axvline(t, color="k", ls=":", lw=0.8)
    ax.legend(fontsize=6, frameon=False, loc="upper left", ncol=3)
    ax.set_ylabel("log-ratio")
    ax = axes[1]
    for m, key in [("frozen", "sys_frozen_err"), ("always", "sys_always_err"), ("gate", f"{tag}_sys_gate_err")]:
        ax.plot(r0[key][j], color=COL[m], lw=1.4 if m == "gate" else 0.9, label=LAB[m])
    mode = r0[f"{tag}_sys_gate_mode"][j].astype(bool)
    yl = ax.get_ylim()
    ax.fill_between(np.arange(len(mode)), yl[0], yl[1], where=mode, color="#d62728", alpha=0.08, lw=0,
                    label="adapted copy active")
    ax.set_ylim(yl)
    for t in (tau, tau2):
        ax.axvline(t, color="k", ls=":", lw=0.8)
    ax.set_ylabel("prediction error")
    ax.set_xlabel("step")
    ax.legend(fontsize=6, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(f"{OUTP}/figures/example_stream.pdf")
    fig.savefig(f"{OUTP}/figures/example_stream.png", dpi=200)
    print("example stream", j)
except Exception as e:  # figure is illustrative only
    print("example figure failed:", e)
