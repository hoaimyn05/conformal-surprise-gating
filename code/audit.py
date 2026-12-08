"""Addendum 2, items 4-8 (exploratory, offline on saved scores and traces).
Usage: python audit.py  -> results/audit.json and paper/tables/audit_*.tex"""
import json, os
import numpy as np
import stream_eval as se

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = {"mnist": (f"{ROOT}/results/raw", json.load(open(f"{ROOT}/code/config.json"))),
        "balls": (f"{ROOT}/results/raw_balls", json.load(open(f"{ROOT}/code/config_balls.json")))}


def alarms(det, x, R):
    return se.run_detector(det, x, R)


def km_survival(first, horizon, grid):
    """Kaplan-Meier survival of time to first alarm (censored at horizon)."""
    first = np.asarray(first, float)
    event = first < horizon
    t = np.where(event, first, horizon)
    out = []
    for g in grid:
        out.append(float(np.mean(t >= g)))           # P(no alarm in the first g monitored steps)
    return out


res = {}
for env, (raw, cfg) in ENVS.items():
    hp, R, T = cfg["hp"], cfg["hp"]["R"], cfg["T"]
    tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
    E = res[env] = {}
    for al in cfg["alphas"]:
        A = E[f"a{al}"] = {"per_seed": []}
        srng = np.random.default_rng(4242)               # same-generator resampling (item 5)
        for seed in range(5):
            d = np.load(f"{raw}/seed{seed}.npz")
            cal_x, _ = se.relative(d["cal_score"].astype(np.float64), R)
            null_x, _ = se.relative(d["null_base_score"].astype(np.float64), R)
            shift_x, _ = se.relative(d["shift_base_score"].astype(np.float64), R)
            rng = np.random.default_rng(1000 + seed)
            cals = {a_: se.calibrate(cal_x, a_, hp["k"], cfg["cusum_kappa"], rng, R, adwin_grid=None)
                    for a_ in cfg["alphas"]}
            cal = cals[al]
            P = {}
            # ---- item 4: calibration audit of the base gate on stationary test streams
            an = alarms(se.make_detector("conf", len(null_x), cal, hp["k"]), null_x, R)[:, R:]
            rise = np.diff(np.concatenate([np.zeros((len(an), 1), bool), an], 1).astype(int), axis=1) == 1
            first = np.where(an.any(1), an.argmax(1), an.shape[1])
            P["open_rate"] = float(an.mean())
            P["episode_rate"] = float(rise.mean())
            P["frac_streams_alarm"] = float(an.any(1).mean())
            P["per_stream_rate_q"] = [float(v) for v in np.percentile(an.mean(1), [50, 90, 99])]
            P["frac_streams_zero"] = float((an.mean(1) == 0).mean())
            P["survival"] = km_survival(first, an.shape[1], [40, 80, 160, 320])  # 320 = all monitored steps
            # ---- item 5: same-generator null audit by resampling calibration streams
            for n_cal in [250, 500]:
                rates = []
                for _ in range(40):                      # 40 splits per seed x 5 seeds = 200
                    perm = srng.permutation(len(cal_x))
                    ci, ti = perm[:n_cal], perm[n_cal:n_cal + 500]
                    c2 = se.calibrate(cal_x[ci], al, hp["k"], cfg["cusum_kappa"], srng, R, adwin_grid=None)
                    a2 = alarms(se.make_detector("conf", len(ti), c2, hp["k"]), cal_x[ti], R)[:, R:]
                    rates.append(a2.mean())
                P[f"same_gen_n{n_cal}"] = [float(v) for v in rates]
            # ---- item 7: persistence ablation k in {1,3,5} (detection), recalibrated
            for k in [1, 3, 5]:
                ck = se.calibrate(cal_x, al, k, cfg["cusum_kappa"], np.random.default_rng(5000 + seed), R,
                                  adwin_grid=None)
                det = lambda S_: se.PersistGate(S_, ck["qk"], k)
                a0 = alarms(det(len(null_x)), null_x, R)[:, R:]
                a1 = alarms(det(len(shift_x)), shift_x, R)
                post = a1[:, tau:tau2]
                hit = post.any(1)
                P[f"k{k}"] = dict(fa=float(a0.mean()),
                                  delay=np.where(hit, post.argmax(1), tau2 - tau).astype(float),
                                  miss=(~hit).astype(float))
            # ---- item 8: standard ADWIN with delta = 0.99
            a0 = se.run_detector(se.Adwin(len(null_x), 0.99), null_x, R)[:, R:]
            a1 = se.run_detector(se.Adwin(len(shift_x), 0.99), shift_x, R)
            post = a1[:, tau:tau2]
            hit = post.any(1)
            P["adwin099"] = dict(fa=float(a0.mean()), delay=np.where(hit, post.argmax(1), tau2 - tau).astype(float),
                                 miss=(~hit).astype(float))
            # ---- item 6: false activations of the adaptive systems before the change
            for m in ["gate", "cusum", "adwin", "gate_nomem"]:
                mode = d[f"a{al}_sys_{m}_mode"]
                pre = mode[:, R:tau]
                act = np.diff(np.concatenate([np.zeros((len(pre), 1), np.int8), pre], 1).astype(int), axis=1) == 1
                P[f"fa_{m}"] = dict(active_frac=float(pre.mean()), activations=float(act.sum(1).mean()),
                                    frac_streams=float(pre.any(1).mean()))
            A["per_seed"].append(P)
        # ---- aggregate over seeds (streams are shared across seeds: average per stream)
        ps = A["per_seed"]
        agg = {}
        for key in ["open_rate", "episode_rate", "frac_streams_alarm", "frac_streams_zero"]:
            v = [p[key] for p in ps]
            agg[key] = dict(mean=float(np.mean(v)), min=float(np.min(v)), max=float(np.max(v)))
        agg["per_stream_rate_q"] = np.mean([p["per_stream_rate_q"] for p in ps], 0).tolist()
        agg["survival"] = np.mean([p["survival"] for p in ps], 0).tolist()
        for n_cal in [250, 500]:
            v = np.concatenate([p[f"same_gen_n{n_cal}"] for p in ps])
            agg[f"same_gen_n{n_cal}"] = dict(mean=float(v.mean()), p5=float(np.percentile(v, 5)),
                                             p95=float(np.percentile(v, 95)), frac_above_alpha=float((v > al).mean()))
        for key in ["k1", "k3", "k5", "adwin099"]:
            dl = np.mean([p[key]["delay"] for p in ps], 0)
            agg[key] = dict(fa=float(np.mean([p[key]["fa"] for p in ps])), median_delay=float(np.median(dl)),
                            miss=float(np.mean([p[key]["miss"].mean() for p in ps])))
        for m in ["gate", "cusum", "adwin", "gate_nomem"]:
            agg[f"fa_{m}"] = {q: float(np.mean([p[f"fa_{m}"][q] for p in ps])) for q in ps[0][f"fa_{m}"]}
        for p in ps:                                  # drop arrays before saving
            for key in ["k1", "k3", "k5", "adwin099"]:
                p[key] = {"fa": p[key]["fa"]}
        A["agg"] = agg
os.makedirs(f"{ROOT}/results", exist_ok=True)
json.dump(res, open(f"{ROOT}/results/audit.json", "w"), indent=1)
for env in res:
    for a in res[env]:
        print(env, a, json.dumps(res[env][a]["agg"])[:1500])
