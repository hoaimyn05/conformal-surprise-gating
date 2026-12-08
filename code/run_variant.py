"""Run the exploratory 'gate_cont' variant (variants.py) on exactly the test streams of an
earlier run, with the calibration reproduced exactly from that run's saved scores.
Usage: [AMII_ENV=balls] python run_variant.py --seed 0 --kind abrupt|gradual
Writes results/raw_variant_<env>_<kind>/seed{seed}.npz"""
import argparse, json, os, time
import numpy as np
import torch
import stream_eval as se
from envsel import make_streams, ENV
from run_main import retry
from variants import run_system_cont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kind", default="abrupt")
    a = ap.parse_args()
    balls = ENV == "balls"
    cfg = json.load(open(f"{ROOT}/code/config_balls.json" if balls else f"{ROOT}/code/config.json"))
    raw = f"{ROOT}/results/raw_balls" if balls else f"{ROOT}/results/raw"
    models = f"{ROOT}/results/models_balls" if balls else f"{ROOT}/results/models"
    out_dir = f"{ROOT}/results/raw_variant_{ENV}_{a.kind}"
    os.makedirs(out_dir, exist_ok=True)
    lock = f"{out_dir}/seed{a.seed}.lock"
    if os.path.exists(lock):
        return
    open(lock, "w").write(str(os.getpid()))
    T, cps, hp, R = cfg["T"], tuple(cfg["change_points"]), cfg["hp"], cfg["hp"]["R"]
    t0 = time.time()
    model = se.load_model(f"{models}/jepa_seed{a.seed}.pt")
    P0 = se.head_params(model)
    rawd = np.load(f"{raw}/seed{a.seed}.npz")
    cal_x, _ = se.relative(rawd["cal_score"].astype(np.float64), R)
    rng = np.random.default_rng(1000 + a.seed)
    cals = {al: se.calibrate(cal_x, al, hp["k"], cfg["cusum_kappa"], rng, R, adwin_grid=cfg["adwin_grid"])
            for al in cfg["alphas"]}
    if a.kind == "abrupt":
        mk = lambda c0: make_streams(cfg["data_seeds"]["shift"] * 1000 + c0, min(20, cfg["n_test"] - c0), T,
                                     cfg["test_split"], "ABA", cfg["g_primary"], cps)
    else:
        mk = lambda c0: make_streams(500 * 1000 + c0, min(20, cfg["n_test"] - c0), T, "test", "ABA",
                                     cfg["g_primary"], cps, ramp=40)
    acc = {}
    for c0 in range(0, cfg["n_test"], 20):
        H, Y = retry(lambda: se.encode(model, mk(c0)["frames"]))
        s0 = se.mse(se.base_pred(H, P0), Y)
        for al, cal in cals.items():
            r = retry(run_system_cont, H, Y, P0, cal, hp, s0)
            for k_, v in [("err", r["err"]), ("upd", r["updates"]), ("mode", r["mode"])]:
                acc.setdefault(f"a{al}_sys_gate_cont_{k_}", []).append(v)
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f"{out_dir}/seed{a.seed}.npz", **{k: np.concatenate(v) for k, v in acc.items()})
    json.dump(dict(seed=a.seed, env=ENV, kind=a.kind, device=se.DEV, sec=round(time.time() - t0, 1)),
              open(f"{out_dir}/seed{a.seed}.json", "w"))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
