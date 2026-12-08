"""Exploratory experiment (not pre-registered in prereg.md; see prereg_addendum.md):
gradual shift on Moving MNIST. Same models, same calibration (reproduced exactly from the
saved calibration scores and the same RNG), same systems; only the test streams change:
the acceleration ramps up linearly over `ramp` frames after the change and ramps down over
`ramp` frames after the return.
Usage: python run_gradual.py --seed 0
Writes results/raw_gradual/seed{seed}.npz/.json."""
import argparse, json, os, time
from collections import defaultdict
import numpy as np
import torch
import stream_eval as se
from data import make_streams
from run_main import retry, detection_metrics, DETS, GATED
import run_main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ramp", type=int, default=40)
    ap.add_argument("--data_seed", type=int, default=500)
    ap.add_argument("--out", default=f"{ROOT}/results/raw_gradual")
    a = ap.parse_args()
    cfg = json.load(open(f"{ROOT}/code/config.json"))
    os.makedirs(a.out, exist_ok=True)
    lock = f"{a.out}/seed{a.seed}.lock"
    if os.path.exists(lock):
        print("seed taken; skipping", flush=True)
        return
    open(lock, "w").write(str(os.getpid()))
    T, cps = cfg["T"], tuple(cfg["change_points"])
    tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
    hp, R = cfg["hp"], cfg["hp"]["R"]
    run_main.R_MON = R
    t0 = time.time()
    model = se.load_model(f"{ROOT}/results/models/jepa_seed{a.seed}.pt")
    P0 = se.head_params(model)
    # reproduce the confirmatory calibration exactly (same scores, same RNG sequence)
    raw = np.load(f"{ROOT}/results/raw/seed{a.seed}.npz")
    cal_x, _ = se.relative(raw["cal_score"].astype(np.float64), R)
    rng = np.random.default_rng(1000 + a.seed)
    cals = {al: se.calibrate(cal_x, al, hp["k"], cfg["cusum_kappa"], rng, R, adwin_grid=cfg["adwin_grid"])
            for al in cfg["alphas"]}
    ref = json.load(open(f"{ROOT}/results/raw/seed{a.seed}.json"))["cal"]
    for al, c in cals.items():
        print(f"alpha {al}: qk {c['qk']:.4f} (confirmatory {ref[f'a{al}']['qk']:.4f})", flush=True)
    info = dict(seed=a.seed, ramp=a.ramp, data_seed=a.data_seed, device=se.DEV,
                gpu=torch.cuda.get_device_name(0) if se.DEV == "cuda" else None)
    g0 = cfg["g_primary"]
    acc = defaultdict(list)

    def load_chunk(c0):
        d = make_streams(a.data_seed * 1000 + c0, min(20, cfg["n_test"] - c0), T, "test", "ABA", g0, cps,
                         ramp=a.ramp)
        return se.encode(model, d["frames"])

    for c0 in range(0, cfg["n_test"], 20):
        H, Y = retry(load_chunk, c0)
        s0 = se.mse(se.base_pred(H, P0), Y)
        acc["shift_base_score"].append(s0.cpu().numpy().astype(np.float32))
        for m in ["frozen", "always"]:
            r = retry(se.run_system, m, H, Y, P0, None, hp, s0=s0)
            acc[f"sys_{m}_err"].append(r["err"].astype(np.float32))
            acc[f"sys_{m}_upd"].append(r["updates"])
        for al, cal in cals.items():
            tag = f"a{al}"
            for m in GATED:
                r = retry(se.run_system, m, H, Y, P0, cal, hp, s0=s0)
                acc[f"{tag}_sys_{m}_err"].append(r["err"].astype(np.float32))
                acc[f"{tag}_sys_{m}_upd"].append(r["updates"])
                acc[f"{tag}_sys_{m}_mode"].append(r["mode"])
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    xs, _ = se.relative(out["shift_base_score"], R)
    for al, cal in cals.items():
        for det in DETS:
            alm = se.run_detector(se.make_detector(det, len(xs), cal, hp["k"]), xs, R)
            pre, delay, miss = detection_metrics(alm, tau, tau2)
            out[f"a{al}_{det}_pre"], out[f"a{al}_{det}_delay"], out[f"a{al}_{det}_miss"] = pre, delay, miss
    np.savez_compressed(f"{a.out}/seed{a.seed}.npz", **out)
    info["sec"] = round(time.time() - t0, 1)
    json.dump(info, open(f"{a.out}/seed{a.seed}.json", "w"), indent=1)
    print("done", info["sec"], flush=True)


if __name__ == "__main__":
    main()
