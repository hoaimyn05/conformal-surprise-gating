"""Confirmatory experiment for one training seed. Hyper-parameters are read from
config.json (locked before the confirmatory run, see prereg.md).
Usage: python run_main.py --seed 0
Writes results/raw/seed{seed}.npz and results/raw/seed{seed}.json."""
import argparse, json, os, time
from collections import defaultdict
import numpy as np
import torch
import stream_eval as se
from envsel import make_streams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ROOT + ("/results/models_balls" if os.environ.get("AMII_ENV") == "balls" else "/results/models")
DETS = ["conf", "conf1", "cusum", "adwin"]
GATED = ["gate", "gate_nomem", "cusum", "adwin"]


R_MON = 40  # overwritten from config in main()


def retry(fn, *args, tries=20, **kw):
    """Retry on CUDA out-of-memory (the GPU is shared with other jobs)."""
    for t in range(tries):
        try:
            return fn(*args, **kw)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("  OOM, retrying in 30s", flush=True)
            time.sleep(30)
    raise RuntimeError("persistent OOM")


def detection_metrics(alarm, tau, seg_end):
    """alarm [S,T] bool -> pre-change alarm rate, delay (censored at seg_end-tau), miss."""
    pre = alarm[:, R_MON:tau].mean(1)
    post = alarm[:, tau:seg_end]
    hit = post.any(1)
    delay = np.where(hit, post.argmax(1), seg_end - tau).astype(float)
    return pre, delay, ~hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=f"{ROOT}/code/config.json")
    ap.add_argument("--out", default=f"{ROOT}/results/raw")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)
    lock = f"{a.out}/seed{a.seed}.lock"      # lets two runner loops share the seed list
    if os.path.exists(lock):
        print("seed already taken by another runner; skipping", flush=True)
        return
    open(lock, "w").write(str(os.getpid()))
    T, cps = cfg["T"], tuple(cfg["change_points"])
    tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
    hp = cfg["hp"]
    D = cfg["data_seeds"]
    split = cfg.get("test_split", "test")
    t0 = time.time()
    model = se.load_model(f"{MODELS}/jepa_seed{a.seed}.pt")
    P0 = se.head_params(model)
    rng = np.random.default_rng(1000 + a.seed)
    info = dict(env=os.environ.get("AMII_ENV", "mnist"), seed=a.seed, device=se.DEV, gpu=torch.cuda.get_device_name(0) if se.DEV == "cuda" else None,
                torch=torch.__version__, cfg=cfg, cal={})
    out = {}

    # ---------------- calibration on base-regime streams (calibration digit split)
    R = hp["R"]
    global R_MON
    R_MON = R
    cal_s = retry(se.stream_scores, model, P0, D["cal"], cfg["n_cal"], T, "cal", "A", 0.0, None)
    cal_x, _ = se.relative(cal_s, R)
    cals = {}
    for alpha in cfg["alphas"]:
        c = se.calibrate(cal_x, alpha, hp["k"], cfg["cusum_kappa"], rng, R, adwin_grid=cfg["adwin_grid"])
        cals[alpha] = c
        info["cal"][f"a{alpha}"] = {k: (float(v) if np.isscalar(v) else v) for k, v in c.items() if k != "adwin_rates"}
        info["cal"][f"a{alpha}"]["adwin_rates"] = {str(k): v for k, v in c["adwin_rates"].items()}
    out["cal_score"] = cal_s.astype(np.float32)
    print(f"calibrated {time.time() - t0:.0f}s", flush=True)

    # ---------------- stationary test streams: false-alarm rates (H1)
    null_s = retry(se.stream_scores, model, P0, D["null"], cfg["n_test"], T, split, "A", 0.0, None)
    out["null_base_score"] = null_s.astype(np.float32)
    null_x, _ = se.relative(null_s, R)
    for alpha, cal in cals.items():
        tag = f"a{alpha}"
        for det in DETS:
            an = se.run_detector(se.make_detector(det, len(null_x), cal, hp["k"]), null_x, R)[:, R:]
            out[f"{tag}_{det}_null_rate"] = an.mean(1)        # over monitored steps only
            on = np.diff(np.concatenate([np.zeros((len(an), 1), bool), an], 1).astype(int), axis=1) == 1
            out[f"{tag}_{det}_null_events"] = on.mean(1)
    print(f"null done {time.time() - t0:.0f}s", flush=True)

    # ---------------- primary shift streams: detection (H2) and adaptive systems (H3-H5)
    g0 = cfg["g_primary"]
    acc = defaultdict(list)
    def load_chunk(c0):
        d = make_streams(D["shift"] * 1000 + c0, min(20, cfg["n_test"] - c0), T, split, "ABA", g0, cps)
        return se.encode(model, d["frames"])

    for c0 in range(0, cfg["n_test"], 20):   # same chunking as se.iter_chunks
        H, Y = retry(load_chunk, c0)
        s0 = se.mse(se.base_pred(H, P0), Y)
        acc["shift_base_score"].append(s0.cpu().numpy().astype(np.float32))
        for m in ["frozen", "always"]:
            r = retry(se.run_system, m, H, Y, P0, None, hp, s0=s0)
            acc[f"sys_{m}_err"].append(r["err"].astype(np.float32))
            acc[f"sys_{m}_upd"].append(r["updates"])
        for alpha, cal in cals.items():
            tag = f"a{alpha}"
            for m in GATED:
                r = retry(se.run_system, m, H, Y, P0, cal, hp, s0=s0)
                acc[f"{tag}_sys_{m}_err"].append(r["err"].astype(np.float32))
                acc[f"{tag}_sys_{m}_upd"].append(r["updates"])
                acc[f"{tag}_sys_{m}_mode"].append(r["mode"])
                acc[f"{tag}_sys_{m}_ntrig"].append(np.array([len(t) for t in r["triggers"]]))
                acc[f"{tag}_sys_{m}_firsttrig"].append(np.array([t[0] if t else -1 for t in r["triggers"]]))
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    for k, v in acc.items():
        out[k] = np.concatenate(v)

    # detection on primary and secondary shift magnitudes
    scores = {g0: out["shift_base_score"]}
    for g in cfg["g_secondary"]:
        scores[g] = retry(se.stream_scores, model, P0, D["shift_sec"], cfg["n_test"], T, split, "ABA", g, cps)
    for alpha, cal in cals.items():
        tag = f"a{alpha}"
        for det in DETS:
            for g, sc in scores.items():
                xs, _ = se.relative(sc, R)
                al = se.run_detector(se.make_detector(det, len(xs), cal, hp["k"]), xs, R)
                pre, delay, miss = detection_metrics(al, tau, tau2)
                out[f"{tag}_{det}_g{g}_pre"] = pre
                out[f"{tag}_{det}_g{g}_delay"] = delay
                out[f"{tag}_{det}_g{g}_miss"] = miss
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(f"{a.out}/seed{a.seed}.npz", **out)
    info["sec"] = round(time.time() - t0, 1)
    json.dump(info, open(f"{a.out}/seed{a.seed}.json", "w"), indent=1, default=float)
    print("done", info["sec"], flush=True)


if __name__ == "__main__":
    main()
