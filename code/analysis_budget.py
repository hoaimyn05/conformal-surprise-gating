"""Addendum 2, items 1-2 (exploratory): budget-matched schedule baselines and burst-size
ablation. Reads results/raw_budget_<env>/seed*.npz and the confirmatory results/raw*/
seed*.npz (frozen, always-adapt, gate with B=10) for the same streams.
Per-stream quantities are averaged over the available seeds; 95% percentile bootstrap
intervals over streams (10,000 resamples) for the paired difference in regime-B error
against the conformal gate + memory (B=10).
Writes results/budget_summary.json and paper/supp/tab_budget.tex."""
import glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = {"mnist": ("raw", "config.json", "Moving MNIST"),
        "balls": ("raw_balls", "config_balls.json", "Bouncing balls")}
ROWS = [("frozen", "Frozen"), ("always", "Always-adapt"), ("gate", r"\textbf{Conf.\ gate + memory} ($B{=}10$)"),
        ("gateB5", r"Conf.\ gate + memory, $B{=}5$"), ("gateB20", r"Conf.\ gate + memory, $B{=}20$"),
        ("periodic10", "Periodic, 3 bursts (30 upd.)"), ("random10", "Random, 3 bursts (30 upd.)"),
        ("periodic25", "Periodic, 9 bursts (90 upd.)"), ("random25", "Random, 9 bursts (90 upd.)")]
NB = 10000
rng = np.random.default_rng(2026)


def ci(x):
    idx = rng.integers(0, len(x), size=(NB, len(x)))
    b = x[idx].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


out, tex = {}, []
for env, (raw, cfgf, envname) in ENVS.items():
    cfg = json.load(open(f"{ROOT}/code/{cfgf}"))
    tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
    seeds = sorted(int(os.path.basename(p)[4:-4]) for p in glob.glob(f"{ROOT}/results/raw_budget_{env}/seed*.npz"))
    if not seeds:
        continue
    Rr = [np.load(f"{ROOT}/results/{raw}/seed{s}.npz") for s in seeds]
    Rb = [np.load(f"{ROOT}/results/raw_budget_{env}/seed{s}.npz") for s in seeds]
    E = out[env] = {"seeds": seeds}
    tex.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{envname}}} ({len(seeds)} seeds)}}\\")
    per = {}
    for al in cfg["alphas"]:
        def get(m, what):
            if m in ("frozen", "always"):
                if what == "upd":
                    return np.full(len(Rr[0]["sys_frozen_err"]), 0.0 if m == "frozen" else 360.0)
                arrs = [r[f"sys_{m}_err"] for r in Rr]
            elif m == "gate":
                key = f"a{al}_sys_gate_{'err' if what == 'err' else 'upd'}"
                arrs = [r[key] for r in Rr]
            else:
                arrs = [r[f"a{al}_sys_{m}_{what}"] for r in Rb]
            if what == "upd":
                return np.mean([a.astype(float) for a in arrs], 0)
            return np.mean(arrs, 0)                       # [S,T] seed-averaged
        F = get("frozen", "err")
        A = get("always", "err")
        G = get("gate", "err")
        fB, aB, gB = F[:, tau:tau2].mean(1), A[:, tau:tau2].mean(1), G[:, tau:tau2].mean(1)
        fA2 = F[:, tau2:].mean(1)
        res = {}
        for m, _ in ROWS:
            e = get(m, "err")
            eB, eA2 = e[:, tau:tau2].mean(1), e[:, tau2:].mean(1)
            rec = float((fB.mean() - eB.mean()) / (fB.mean() - aB.mean())) if env == "mnist" else None
            res[m] = dict(A1=float(e[:, :tau].mean()), B=float(eB.mean()), rec=rec,
                          dA2=float(eA2.mean() / fA2.mean() - 1), upd=float(get(m, "upd").mean()),
                          dB_vs_gate=float((eB - gB).mean()), dB_vs_gate_ci=ci(eB - gB))
        E[f"a{al}"] = res
        per[al] = res
    for m, nm in ROWS:
        c = []
        for al in cfg["alphas"]:
            r = per[al][m]
            rec = "N/A" if r["rec"] is None else f"{r['rec']:.2f}"
            d = "--" if m == "gate" else f"{r['dB_vs_gate']:+.4f}"
            c.append(f"{r['B']:.4f} & {rec} & {100 * r['dA2']:+.1f} & {r['upd']:.0f} & {d}")
        tex.append(f"{nm} & {c[0]} & {c[1]} \\\\")
    tex.append(r"\midrule")
if tex:
    tex.pop()
json.dump(out, open(f"{ROOT}/results/budget_summary.json", "w"), indent=1)
os.makedirs(f"{ROOT}/paper/supp", exist_ok=True)
open(f"{ROOT}/paper/supp/tab_budget.tex", "w", encoding="utf8").write("\n".join(tex) + "\n")
# rows for Table 4 of the paper (same columns as systems.tex: A1, B, Rec., dA2 %, Upd.)
MAIN = [("periodic25", r"Periodic, 9 bursts$^\dagger$"), ("random25", r"Random, 9 bursts$^\dagger$")]
for env in out:
    rows = []
    for m, nm in MAIN:
        c = []
        for al in ["a0.01", "a0.05"]:
            r = out[env][al][m]
            rec = "N/A" if r["rec"] is None else f"{r['rec']:.2f}"
            c.append(f"{r['A1']:.4f} & {r['B']:.4f} & {rec} & {100 * r['dA2']:+.1f} & {r['upd']:.0f}")
        rows.append(f"{nm} & {c[0]} & {c[1]} \\\\")
    open(f"{ROOT}/paper/tables/budget_{env}.tex", "w", encoding="utf8").write("\n".join(rows) + "\n")
for env in out:
    for a in [k for k in out[env] if k.startswith("a")]:
        for m, r in out[env][a].items():
            print(env, a, f"{m:11s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
