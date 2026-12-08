"""Exploratory analyses (prereg_addendum.md, section B): gradual shift on Moving MNIST and
the conformal CUSUM baseline. Descriptive only (bootstrap CIs by stream, no tests).
Usage: python analysis_extra.py   -> results/raw_gradual/summary_extra.json,
                                     paper/tables/gradual.tex, paper/tables/ccusum.tex"""
import glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = json.load(open(f"{ROOT}/code/config.json"))
tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
GR = f"{ROOT}/results/raw_gradual"
R = [dict(np.load(f)) for f in sorted(glob.glob(f"{GR}/seed*.npz"))]
brng = np.random.default_rng(54321)


def savg(key, f=lambda x: x):
    return np.mean([f(r[key]) for r in R], 0)


def boot_ci(fn, *arrs, nb=5000):
    n = len(arrs[0])
    idx = brng.integers(0, n, size=(nb, n))
    b = np.array([fn(*[a[i] for a in arrs]) for i in idx])
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def seg(e, a, b):
    return e[:, a:b].mean(1)


out = {"n_seeds": len(R), "per_alpha": {}}
eF, eA = savg("sys_frozen_err"), savg("sys_always_err")
for al in cfg["alphas"]:
    tag = f"a{al}"
    S = {"systems": {}, "detection": {}}
    sysE = {"frozen": eF, "always": eA}
    upd = {"frozen": np.zeros(len(eF)), "always": savg("sys_always_upd", lambda x: x.astype(float))}
    for m in ["gate", "gate_nomem", "cusum", "adwin"]:
        sysE[m] = savg(f"{tag}_sys_{m}_err")
        upd[m] = savg(f"{tag}_sys_{m}_upd", lambda x: x.astype(float))
    FB, AB = seg(eF, tau, tau2), seg(eA, tau, tau2)
    FA2 = seg(eF, tau2, None)
    for m, e in sysE.items():
        B, A2 = seg(e, tau, tau2), seg(e, tau2, None)
        d = dict(A1=float(seg(e, 0, tau).mean()), B=float(B.mean()),
                 rec=float((FB.mean() - B.mean()) / (FB.mean() - AB.mean())),
                 dA2=float(A2.mean() / FA2.mean() - 1), upd=float(upd[m].mean()),
                 upd_ratio=float(upd[m].mean() / upd["always"].mean()))
        if m not in ("frozen", "always"):
            d["rec_ci"] = boot_ci(lambda f, g, a: (f.mean() - g.mean()) / (f.mean() - a.mean()), FB, B, AB)
            d["dA2_ci"] = boot_ci(lambda g, f: g.mean() / f.mean() - 1, A2, FA2)
        S["systems"][m] = d
    for det in ["conf", "conf1", "cusum", "adwin"]:
        dl = savg(f"{tag}_{det}_delay")
        S["detection"][det] = dict(median_delay=float(np.median(dl)), mean_delay=float(dl.mean()),
                                   miss=float(savg(f"{tag}_{det}_miss", lambda x: x.astype(float)).mean()))
    out["per_alpha"][tag] = S
cc = json.load(open(f"{ROOT}/results/raw/conformal_cusum.json"))
out["conformal_cusum_mnist"] = cc
json.dump(out, open(f"{GR}/summary_extra.json", "w"), indent=1)

# ------------------------------------------------------------------ LaTeX rows
names = {"frozen": "Frozen", "always": "Always-adapt", "gate": r"\textbf{Conformal gate + memory}",
         "gate_nomem": "Conformal gate, no memory", "cusum": "CUSUM gate + memory", "adwin": "ADWIN gate + memory"}
rows = []
for m in ["frozen", "always", "gate", "gate_nomem", "cusum", "adwin"]:
    cells = [names[m]]
    for al in cfg["alphas"]:
        s = out["per_alpha"][f"a{al}"]["systems"][m]
        cells += [f"{s['A1']:.4f}", f"{s['B']:.4f}", f"{s['rec']:.2f}", f"{100 * s['dA2']:+.1f}", f"{s['upd']:.0f}"]
    rows.append(" & ".join(cells) + r" \\")
os.makedirs(f"{ROOT}/paper/tables", exist_ok=True)
open(f"{ROOT}/paper/tables/gradual.tex", "w").write("\n".join(rows) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "conformal_cusum_mnist"}, indent=1)[:4000])


# ------------------------------------------------------------------ continuous variant + conformal CUSUM rows
def fmt_sys(d):
    return [f"{d['A1']:.4f}", f"{d['B']:.4f}", f"{d['rec']:.2f}", f"{100 * d['dA2']:+.1f}", f"{d['upd']:.0f}"]


def cont_metrics(base_dir, var_dir, cfg_):
    """Metrics of gate_cont, with frozen / always-adapt taken from the base run (same streams)."""
    fs = sorted(glob.glob(f"{var_dir}/seed*.npz"))
    if not fs:
        return None
    Rb = [dict(np.load(f"{base_dir}/{os.path.basename(f)}")) for f in fs]
    Rv = [dict(np.load(f)) for f in fs]
    t1, t2 = cfg_["tau_step"], cfg_["tau2_step"]
    eF = np.mean([r["sys_frozen_err"] for r in Rb], 0)
    eA = np.mean([r["sys_always_err"] for r in Rb], 0)
    uA = np.mean([r["sys_always_upd"].astype(float) for r in Rb], 0)
    res = {"n_seeds": len(fs)}
    for al in cfg_["alphas"]:
        e = np.mean([r[f"a{al}_sys_gate_cont_err"] for r in Rv], 0)
        u = np.mean([r[f"a{al}_sys_gate_cont_upd"].astype(float) for r in Rv], 0)
        FB, AB, B = seg(eF, t1, t2), seg(eA, t1, t2), seg(e, t1, t2)
        FA2, A2 = seg(eF, t2, None), seg(e, t2, None)
        res[f"a{al}"] = dict(A1=float(seg(e, 0, t1).mean()), B=float(B.mean()),
                             rec=float((FB.mean() - B.mean()) / (FB.mean() - AB.mean())),
                             rec_ci=boot_ci(lambda f, g, a: (f.mean() - g.mean()) / (f.mean() - a.mean()), FB, B, AB),
                             dA2=float(A2.mean() / FA2.mean() - 1),
                             dA2_ci=boot_ci(lambda g, f: g.mean() / f.mean() - 1, A2, FA2),
                             upd=float(u.mean()), upd_ratio=float(u.mean() / uA.mean()),
                             A2early=float(seg(e, t2, t2 + 30).mean() / seg(eF, t2, t2 + 30).mean() - 1))
    return res


cfgb = json.load(open(f"{ROOT}/code/config_balls.json"))
extra = {}
for name, base, var, cf in [("mnist_abrupt", f"{ROOT}/results/raw", f"{ROOT}/results/raw_variant_mnist_abrupt", cfg),
                            ("mnist_gradual", GR, f"{ROOT}/results/raw_variant_mnist_gradual", cfg),
                            ("balls_abrupt", f"{ROOT}/results/raw_balls", f"{ROOT}/results/raw_variant_balls_abrupt", cfgb)]:
    m = cont_metrics(base, var, cf)
    extra[name] = m
    if m is not None:
        row = [r"Gate + memory, continuous$^\dagger$"]
        for al in cf["alphas"]:
            row += fmt_sys(m[f"a{al}"])
        open(f"{ROOT}/paper/tables/cont_{name}.tex", "w").write(" & ".join(row) + r" \\" + "\n")
for name, raw_dir in [("mnist", f"{ROOT}/results/raw"), ("balls", f"{ROOT}/results/raw_balls")]:
    f = f"{raw_dir}/conformal_cusum.json"
    if not os.path.exists(f):
        continue
    cc = json.load(open(f))
    extra[f"ccusum_{name}"] = cc
    rows = []
    for mode, lab in [("nominal", r"Conf.\ CUSUM, $h=\ln(1/\alpha)^\dagger$"),
                      ("calibrated", r"Conf.\ CUSUM, calibrated$^\dagger$")]:
        cells = [lab]
        for al in cfg["alphas"]:
            s = cc[f"a{al}_{mode}"]
            cells += [f"{s['null_rate']:.4f}", f"{s['shift_delay']:.1f}", f"{100 * s['shift_miss']:.1f}", "--", "--"]
        rows.append(" & ".join(cells) + r" \\")
    open(f"{ROOT}/paper/tables/ccusum_{name}.tex", "w").write("\n".join(rows) + "\n")
json.dump(extra, open(f"{GR}/summary_variants.json", "w"), indent=1)
print(json.dumps(extra, indent=1)[:3000])
