"""Addendum 3 analyses (exploratory): R2 seed-level bootstrap, R1 H3 on the balls with a
tuned lr/W, R3 sensitivity to k and k_r. Writes results/robust_summary.json."""
import glob, json, os
import numpy as np
from scipy import stats
import stream_eval as se

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB = 10000
ENVS = {"mnist": ("raw", "config.json"), "balls": ("raw_balls", "config_balls.json")}


def load(env):
    rawdir, cfgf = ENVS[env]
    cfg = json.load(open(f"{ROOT}/code/{cfgf}"))
    R = [dict(np.load(f)) for f in sorted(glob.glob(f"{ROOT}/results/{rawdir}/seed*.npz"))]
    return cfg, R


def wil_less(d):
    d = np.asarray(d, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, alternative="less", zero_method="wilcox").pvalue)


def stats_fns(cfg, tag):
    tau, tau2, G0 = cfg["tau_step"], cfg["tau2_step"], cfg["g_primary"]
    seg = lambda e, a, b: e[:, a:b].mean(1)
    # per-seed per-stream arrays -> statistic, given seed weights (list of seed arrays already averaged)
    keys = dict(rate=f"{tag}_conf_null_rate", dc=f"{tag}_conf_g{G0}_delay", du=f"{tag}_cusum_g{G0}_delay",
                F="sys_frozen_err", A="sys_always_err", G=f"{tag}_sys_gate_err",
                uG=f"{tag}_sys_gate_upd", uA="sys_always_upd")

    def per_seed(r):
        return dict(rate=r[keys["rate"]], dc=r[keys["dc"]], du=r[keys["du"]],
                    FB=seg(r[keys["F"]], tau, tau2), AB=seg(r[keys["A"]], tau, tau2), GB=seg(r[keys["G"]], tau, tau2),
                    FA2=seg(r[keys["F"]], tau2, None), AA2=seg(r[keys["A"]], tau2, None),
                    GA2=seg(r[keys["G"]], tau2, None), uG=r[keys["uG"]].astype(float), uA=r[keys["uA"]].astype(float))

    def stat(d):
        return dict(H1=d["rate"].mean(),
                    H2=np.median(d["dc"]) / max(np.median(d["du"]), 1e-9),
                    H3=(d["FB"].mean() - d["GB"].mean()) / (d["FB"].mean() - d["AB"].mean()),
                    H4g=d["GA2"].mean() / d["FA2"].mean(), H4a=d["AA2"].mean() / d["FA2"].mean(),
                    H5=d["uG"].mean() / d["uA"].mean())
    return per_seed, stat


def r2(env):
    cfg, R = load(env)
    rng = np.random.default_rng(2027)
    out = {}
    for al in cfg["alphas"]:
        tag = f"a{al}"
        per_seed, stat = stats_fns(cfg, tag)
        P = [per_seed(r) for r in R]
        ns, n = len(P), len(P[0]["rate"])
        names = list(P[0].keys())
        Arr = {k: np.stack([p[k] for p in P]) for k in names}          # [seed, stream]
        full = stat({k: v.mean(0) for k, v in Arr.items()})
        seeds_est = [stat(p) for p in P]
        bs = {h: [] for h in full}
        bs_seed = {h: [] for h in full}
        for _ in range(NB):
            si = rng.integers(0, ns, ns)
            ti = rng.integers(0, n, n)
            s = stat({k: v[si][:, ti].mean(0) for k, v in Arr.items()})
            s2 = stat({k: v[si].mean(0) for k, v in Arr.items()})       # seeds only
            for h in full:
                bs[h].append(s[h])
                bs_seed[h].append(s2[h])
        out[tag] = {h: dict(est=float(full[h]),
                            ci_two_stage=[float(np.nanpercentile(bs[h], 2.5)), float(np.nanpercentile(bs[h], 97.5))],
                            ci_seeds_only=[float(np.nanpercentile(bs_seed[h], 2.5)), float(np.nanpercentile(bs_seed[h], 97.5))],
                            per_seed=[float(s[h]) for s in seeds_est])
                    for h in full}
    return out


def r1():
    files = sorted(glob.glob(f"{ROOT}/results/raw_h3_balls/seed*.npz"))
    if len(files) < 5:
        return None
    cfg, R = load("balls")
    tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
    H = [dict(np.load(f)) for f in files]
    seg = lambda e, a, b: e[:, a:b].mean(1)
    sav = lambda L, k, f=lambda x: x: np.mean([f(r[k]) for r in L], 0)
    eF = sav(R, "sys_frozen_err")
    eA = sav(H, "sys_always_err_err") if "sys_always_err_err" in H[0] else sav(H, "sys_always_err")
    rng = np.random.default_rng(12345)
    out = dict(hp=json.load(open(files[0].replace(".npz", ".json")))["hp"])
    FB, AB = seg(eF, tau, tau2), seg(eA, tau, tau2)
    FA2, AA2 = seg(eF, tau2, None), seg(eA, tau2, None)
    out["always"] = dict(B=float(AB.mean()), frozen_B=float(FB.mean()), A2_ratio=float(AA2.mean() / FA2.mean()),
                         A1=float(seg(eA, 0, tau).mean()), frozen_A1=float(seg(eF, 0, tau).mean()))
    n = len(FB)
    idx = rng.integers(0, n, (NB, n))
    for al in cfg["alphas"]:
        tag = f"a{al}"
        eG = sav(H, f"{tag}_sys_gate_err")
        GB, GA2 = seg(eG, tau, tau2), seg(eG, tau2, None)
        uG = sav(H, f"{tag}_sys_gate_upd", lambda x: x.astype(float))
        uA = sav(H, "sys_always_upd", lambda x: x.astype(float))
        den = FB.mean() - AB.mean()
        rec = (FB.mean() - GB.mean()) / den if den > 0 else float("nan")
        b = np.array([(FB[i].mean() - GB[i].mean()) / (FB[i].mean() - AB[i].mean()) for i in idx])
        out[tag] = dict(gate_B=float(GB.mean()), H3=float(rec),
                        H3_ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if den > 0 else None,
                        H3_p_unadj=wil_less(-((FB - GB) - 0.7 * (FB - AB))),
                        gate_A2_ratio=float(GA2.mean() / FA2.mean()), upd_ratio=float(uG.mean() / uA.mean()))
    return out


def r3(env):
    files = sorted(glob.glob(f"{ROOT}/results/raw_sens_{env}/seed*.npz"))
    if len(files) < 5:
        return None
    cfg, R = load(env)
    S = [dict(np.load(f)) for f in files]
    tau, tau2, G0, Rr = cfg["tau_step"], cfg["tau2_step"], cfg["g_primary"], cfg["hp"]["R"]
    seg = lambda e, a, b: e[:, a:b].mean(1)
    sav = lambda L, k, f=lambda x: x: np.mean([f(r[k]) for r in L], 0)
    eF, eA = sav(R, "sys_frozen_err"), sav(R, "sys_always_err")
    uA = sav(R, "sys_always_upd", lambda x: x.astype(float))
    FB, AB, FA2 = seg(eF, tau, tau2).mean(), seg(eA, tau, tau2).mean(), seg(eF, tau2, None).mean()
    out = {}
    names = ["base", "k1", "k5", "kr4", "kr16"]
    for name in names:
        if name == "base":
            G = sav(R, "a0.05_sys_gate_err")
            uG = sav(R, "a0.05_sys_gate_upd", lambda x: x.astype(float))
        else:
            G = sav(S, f"a0.05_sys_gate_{name}_err")
            uG = sav(S, f"a0.05_sys_gate_{name}_upd", lambda x: x.astype(float))
        k = {"k1": 1, "k5": 5}.get(name, 3)
        rates, delays, misses = [], [], []
        for r, s in zip(R, S):
            q = s["q_k1"][0] if k == 1 else (s["q_k5"][0] if k == 5 else s["q_kr4"][0])
            xn, _ = se.relative(r["null_base_score"].astype(np.float64), Rr)
            al_n = se.run_detector(se.PersistGate(len(xn), q, k), xn, Rr)
            rates.append(al_n[:, Rr:].mean(1))
            xs, _ = se.relative(r["shift_base_score"].astype(np.float64), Rr)
            al_s = se.run_detector(se.PersistGate(len(xs), q, k), xs, Rr)
            post = al_s[:, tau:tau2]
            hit = post.any(1)
            delays.append(np.where(hit, post.argmax(1), tau2 - tau).astype(float))
            misses.append(~hit)
        out[name] = dict(k=k, k_revert={"kr4": 4, "kr16": 16}.get(name, 8),
                         open_rate=float(np.mean(rates, 0).mean()), median_delay=float(np.median(np.mean(delays, 0))),
                         miss=float(np.mean(misses, 0).mean()),
                         rec=float((FB - seg(G, tau, tau2).mean()) / (FB - AB)) if FB > AB else None,
                         A2_ratio=float(seg(G, tau2, None).mean() / FA2), upd_ratio=float(uG.mean() / uA.mean()))
    # sanity: the confirmatory k=3 values must be reproduced by this code path
    out["_check_conf_rate_a0.05"] = float(sav(R, "a0.05_conf_null_rate").mean())
    return out


if __name__ == "__main__":
    res = {"R2": {e: r2(e) for e in ENVS}, "R1": r1(), "R3": {e: r3(e) for e in ENVS}}
    json.dump(res, open(f"{ROOT}/results/robust_summary.json", "w"), indent=1)
    print(json.dumps(res["R2"], indent=None)[:3000])
    print("R1", res["R1"])
    print("R3", json.dumps(res["R3"], indent=1))
