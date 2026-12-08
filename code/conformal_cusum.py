"""Exploratory baseline (prereg_addendum.md): conformal CUSUM change detector in the sense
of Vovk et al. (COPA 2017/2021/2025), run offline on the saved base-model surprise scores.

Conformal p-value of each monitored score x_t against a fixed reference set (the pooled
monitored scores of the calibration streams; inductive / conditional conformal martingale):
    p_t = (#{ref >= x_t} + 1) / (n_ref + 1)        (large surprise -> small p)
Betting function: the mixture of power calibrators, f(p) = (1 - p + p ln p) / (p ln^2 p).
CUSUM on the log test martingale: C_t = max(0, C_{t-1} + ln f(p_t)); alarm while C_t > h.

Two thresholds are compared:
  * nominal  h = ln(1/alpha): under i.i.d. scores the martingale argument bounds the
    alarm frequency by about alpha (ARL >= 1/alpha);
  * calibrated h: the split-conformal quantile of C at one uniformly random monitored step
    per calibration stream (the same procedure as for our gate and CUSUM).
The within-stream scores are autocorrelated, so the i.i.d. premise of the nominal
threshold does not hold here; the experiment measures how much that matters.

Usage: python conformal_cusum.py <raw_dir> [<raw_dir_gradual>]  -> <raw_dir>/conformal_cusum.json
"""
import json, os, sys
import numpy as np
import stream_eval as se

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def betting(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    lp = np.log(p)
    return (1 - p + p * lp) / (p * lp ** 2)


def cusum_path(x, ref_sorted, R):
    S, T = x.shape
    n = len(ref_sorted)
    C = np.zeros((S, T))
    c = np.zeros(S)
    for i in range(R, T):
        ge = n - np.searchsorted(ref_sorted, x[:, i], side="left")
        p = (ge + 1) / (n + 1)
        c = np.maximum(0.0, c + np.log(betting(p)))
        C[:, i] = c
    return C


def det_metrics(alarm, R, tau, tau2):
    pre = alarm[:, R:tau].mean(1)
    post = alarm[:, tau:tau2]
    hit = post.any(1)
    delay = np.where(hit, post.argmax(1), tau2 - tau).astype(float)
    return pre, delay, ~hit


def main():
    raw = sys.argv[1]
    grad = sys.argv[2] if len(sys.argv) > 2 else None
    cfgp = f"{ROOT}/code/config_balls.json" if "balls" in raw else f"{ROOT}/code/config.json"
    cfg = json.load(open(cfgp))
    R, tau, tau2 = cfg["hp"]["R"], cfg["tau_step"], cfg["tau2_step"]
    res = {}
    for seed in range(5):
        f = f"{raw}/seed{seed}.npz"
        if not os.path.exists(f):
            continue
        d = np.load(f)
        cal_x, _ = se.relative(d["cal_score"].astype(np.float64), R)
        ref = np.sort(cal_x[:, R:].ravel())
        Ccal = cusum_path(cal_x, ref, R)
        rng = np.random.default_rng(7000 + seed)
        ii = rng.integers(R, cal_x.shape[1], size=len(cal_x))
        sets = {"null": d["null_base_score"], "shift": d["shift_base_score"]}
        if grad and os.path.exists(f"{grad}/seed{seed}.npz"):
            sets["gradual"] = np.load(f"{grad}/seed{seed}.npz")["shift_base_score"]
        paths = {k: cusum_path(se.relative(v.astype(np.float64), R)[0], ref, R) for k, v in sets.items()}
        for al in cfg["alphas"]:
            for mode, h in [("nominal", float(np.log(1 / al))),
                            ("calibrated", float(se.conformal_quantile(Ccal[np.arange(len(Ccal)), ii], al)))]:
                key = f"a{al}_{mode}"
                r = res.setdefault(key, {"h": [], "null_rate": [], "null_events": []})
                r["h"].append(h)
                an = paths["null"][:, R:] > h
                r["null_rate"].append(an.mean(1))
                on = np.diff(np.concatenate([np.zeros((len(an), 1), bool), an], 1).astype(int), axis=1) == 1
                r["null_events"].append(on.mean(1))
                for k in [k for k in paths if k != "null"]:
                    pre, delay, miss = det_metrics(paths[k] > h, R, tau, tau2)
                    r.setdefault(f"{k}_delay", []).append(delay)
                    r.setdefault(f"{k}_miss", []).append(miss.astype(float))
                    r.setdefault(f"{k}_pre", []).append(pre)
    summ = {}
    for key, r in res.items():
        s = {"h": [round(v, 3) for v in r["h"]]}
        for m, v in r.items():
            if m == "h":
                continue
            arr = np.mean(np.stack(v), 0)          # seed-averaged per stream
            s[m] = float(np.median(arr)) if m.endswith("delay") else float(arr.mean())
            if m.endswith("delay"):
                s[m + "_mean"] = float(arr.mean())
        summ[key] = s
    out = f"{raw}/conformal_cusum.json"
    json.dump(summ, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
