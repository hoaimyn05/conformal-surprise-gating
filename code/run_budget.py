"""Addendum 2 (exploratory, locked before running): budget-matched schedule baselines and
a burst-size ablation, on exactly the abrupt test streams of the confirmatory runs, with
the calibration reproduced exactly from the saved scores.
  periodic{10,25}, random{10,25}: bursts of B=10 at scheduled times; budget caps of 10%
      and 25% of always-adapt's 360 steps, i.e. 3 and 9 bursts (30 and 90 updates);
      same tail, optimiser, window and regime memory as the gate, no detector.
  gateB5, gateB20: the conformal gate + memory with burst size 5 or 20 (everything else
      unchanged).
Usage: [AMII_ENV=balls] python run_budget.py --seed 0
Writes results/raw_budget_<env>/seed{seed}.npz"""
import argparse, json, os, time
import numpy as np
import torch
import stream_eval as se
from envsel import make_streams, ENV
from run_main import retry
from variants import run_system_sched, schedule_times

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPS = {"10": 3, "25": 9}       # number of bursts of B=10 within 10% / 25% of 360 updates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    balls = ENV == "balls"
    cfg = json.load(open(f"{ROOT}/code/config_balls.json" if balls else f"{ROOT}/code/config.json"))
    raw = f"{ROOT}/results/raw_balls" if balls else f"{ROOT}/results/raw"
    models = f"{ROOT}/results/models_balls" if balls else f"{ROOT}/results/models"
    out_dir = f"{ROOT}/results/raw_budget_{ENV}"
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
    srng = np.random.default_rng(777 + a.seed)          # schedule RNG, independent of data
    mk = lambda c0: make_streams(cfg["data_seeds"]["shift"] * 1000 + c0, min(20, cfg["n_test"] - c0), T,
                                 cfg["test_split"], "ABA", cfg["g_primary"], cps)
    acc = {}

    def put(key, r):
        for k_, v in [("err", r["err"]), ("upd", r["updates"]), ("mode", r["mode"])]:
            acc.setdefault(f"{key}_{k_}", []).append(v)

    for c0 in range(0, cfg["n_test"], 20):
        H, Y = retry(lambda: se.encode(model, mk(c0)["frames"]))
        s0 = se.mse(se.base_pred(H, P0), Y)
        S = H.shape[0]
        sched = {f"{kind}{cap}": schedule_times(kind, S, T, R, nb, srng)
                 for kind in ["periodic", "random"] for cap, nb in CAPS.items()}
        for al, cal in cals.items():
            for name, tm in sched.items():
                put(f"a{al}_sys_{name}", retry(run_system_sched, H, Y, P0, cal, hp, s0, tm))
            for B in [5, 20]:
                hpB = dict(hp, burst=B)
                put(f"a{al}_sys_gateB{B}", retry(se.run_system, "gate", H, Y, P0, cal, hpB, s0=s0))
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f"{out_dir}/seed{a.seed}.npz", **{k: np.concatenate(v) for k, v in acc.items()})
    json.dump(dict(seed=a.seed, env=ENV, device=se.DEV, sec=round(time.time() - t0, 1)),
              open(f"{out_dir}/seed{a.seed}.json", "w"))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
