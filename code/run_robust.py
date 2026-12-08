"""Addendum 3 (exploratory, locked before running): robustness checks.
  sens   : gate+memory at alpha=0.05 with k in {1,5} or k_r in {4,16}  -> results/raw_sens_<env>/seed{s}.npz
  tune   : balls only, dev model seed 99, always-adapt grid over lr x W  -> results/robust_tune_balls.json
  h3     : balls only, always-adapt and gate+memory with the tuned lr, W -> results/raw_h3_balls/seed{s}.npz
Usage: [AMII_ENV=balls] python run_robust.py sens --seed 0
       AMII_ENV=balls python run_robust.py tune
       AMII_ENV=balls python run_robust.py h3 --seed 0"""
import argparse, json, os, time
import numpy as np
import torch
import stream_eval as se
from envsel import make_streams, ENV
from run_main import retry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENS = {"k1": dict(k=1), "k5": dict(k=5), "kr4": dict(k_revert=4), "kr16": dict(k_revert=16)}
LRS, WS = [3e-4, 1e-3, 3e-3, 1e-2], [16, 32, 64]


def setup(seed):
    balls = ENV == "balls"
    cfg = json.load(open(f"{ROOT}/code/config_balls.json" if balls else f"{ROOT}/code/config.json"))
    raw = f"{ROOT}/results/raw_balls" if balls else f"{ROOT}/results/raw"
    models = f"{ROOT}/results/models_balls" if balls else f"{ROOT}/results/models"
    return cfg, raw, models


def mk_fn(cfg):
    T, cps = cfg["T"], tuple(cfg["change_points"])
    return lambda c0: make_streams(cfg["data_seeds"]["shift"] * 1000 + c0, min(20, cfg["n_test"] - c0), T,
                                   cfg["test_split"], "ABA", cfg["g_primary"], cps)


def put(acc, key, r):
    for k_, v in [("err", r["err"]), ("upd", r["updates"]), ("mode", r["mode"])]:
        acc.setdefault(f"{key}_{k_}", []).append(v)


def run_sens(seed):
    cfg, raw, models = setup(seed)
    out_dir = f"{ROOT}/results/raw_sens_{ENV}"
    os.makedirs(out_dir, exist_ok=True)
    hp, R, al = cfg["hp"], cfg["hp"]["R"], 0.05
    model = se.load_model(f"{models}/jepa_seed{seed}.pt")
    P0 = se.head_params(model)
    rawd = np.load(f"{raw}/seed{seed}.npz")
    cal_x, _ = se.relative(rawd["cal_score"].astype(np.float64), R)
    n = len(cal_x)

    def cal_rng():
        # the confirmatory run drew the alpha=0.01 calibration steps first, then alpha=0.05
        g = np.random.default_rng(1000 + seed)
        g.integers(R, cal_x.shape[1], size=n)
        return g

    ref = json.load(open(f"{raw}/seed{seed}.json"))["cal"][f"a{al}"]
    chk = se.calibrate(cal_x, al, hp["k"], cfg["cusum_kappa"], cal_rng(), R)
    assert abs(chk["qk"] - ref["qk"]) < 1e-9 and abs(chk["q1"] - ref["q1"]) < 1e-9, (chk["qk"], ref["qk"])
    cals = {}
    for name, ch in SENS.items():   # same calibration steps for every k as in the confirmatory run
        k = ch.get("k", hp["k"])
        cals[name] = se.calibrate(cal_x, al, k, cfg["cusum_kappa"], cal_rng(), R)
    mk = mk_fn(cfg)
    acc = {}
    t0 = time.time()
    for c0 in range(0, cfg["n_test"], 20):
        H, Y = retry(lambda: se.encode(model, mk(c0)["frames"]))
        s0 = se.mse(se.base_pred(H, P0), Y)
        for name, ch in SENS.items():
            put(acc, f"a{al}_sys_gate_{name}", retry(se.run_system, "gate", H, Y, P0, cals[name], dict(hp, **ch), s0=s0))
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    for name in SENS:
        out[f"q_{name}"] = np.array([cals[name]["qk"], cals[name]["q1"]])
    np.savez_compressed(f"{out_dir}/seed{seed}.npz", **out)
    json.dump(dict(seed=seed, env=ENV, device=se.DEV, sec=round(time.time() - t0, 1)),
              open(f"{out_dir}/seed{seed}.json", "w"))


def run_tune():
    assert ENV == "balls"
    cfg, raw, models = setup(99)
    T, cps, hp = cfg["T"], tuple(cfg["change_points"]), cfg["hp"]
    tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
    model = se.load_model(f"{models}/jepa_seed99.pt")
    P0 = se.head_params(model)
    res = {}
    t0 = time.time()
    for c0 in range(0, 100, 20):
        H, Y = retry(lambda: se.encode(model, make_streams(902 * 1000 + c0, 20, T, "cal", "ABA",
                                                           cfg["g_primary"], cps)["frames"]))
        s0 = se.mse(se.base_pred(H, P0), Y)
        res.setdefault("frozen", []).append(s0.cpu().numpy())
        for lr in LRS:
            for W in WS:
                r = retry(se.run_system, "always", H, Y, P0, None, dict(hp, lr=lr, W=W), s0=s0)
                res.setdefault(f"{lr}_{W}", []).append(r["err"])
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    E = {k: np.concatenate(v) for k, v in res.items()}
    tab = {k: dict(B=float(e[:, tau:tau2].mean()), A1=float(e[:, :tau].mean()), A2=float(e[:, tau2:].mean()))
           for k, e in E.items()}
    cands = [(tab[f"{lr}_{W}"]["B"], lr, W) for lr in LRS for W in WS]
    best = min(cands, key=lambda c: (round(c[0], 6), c[1]))
    json.dump(dict(table=tab, best=dict(lr=best[1], W=best[2]), device=se.DEV, sec=round(time.time() - t0, 1)),
              open(f"{ROOT}/results/robust_tune_balls.json", "w"), indent=1)
    print("best", best, flush=True)


def run_h3(seed):
    assert ENV == "balls"
    cfg, raw, models = setup(seed)
    best = json.load(open(f"{ROOT}/results/robust_tune_balls.json"))["best"]
    hp = dict(cfg["hp"], lr=best["lr"], W=best["W"])
    R = hp["R"]
    out_dir = f"{ROOT}/results/raw_h3_balls"
    os.makedirs(out_dir, exist_ok=True)
    model = se.load_model(f"{models}/jepa_seed{seed}.pt")
    P0 = se.head_params(model)
    rawd = np.load(f"{raw}/seed{seed}.npz")
    cal_x, _ = se.relative(rawd["cal_score"].astype(np.float64), R)
    rng = np.random.default_rng(1000 + seed)
    cals = {al: se.calibrate(cal_x, al, hp["k"], cfg["cusum_kappa"], rng, R, adwin_grid=cfg["adwin_grid"])
            for al in cfg["alphas"]}
    mk = mk_fn(cfg)
    acc = {}
    t0 = time.time()
    for c0 in range(0, cfg["n_test"], 20):
        H, Y = retry(lambda: se.encode(model, mk(c0)["frames"]))
        s0 = se.mse(se.base_pred(H, P0), Y)
        put(acc, "sys_always", retry(se.run_system, "always", H, Y, P0, None, hp, s0=s0))
        for al, cal in cals.items():
            put(acc, f"a{al}_sys_gate", retry(se.run_system, "gate", H, Y, P0, cal, hp, s0=s0))
        del H, Y, s0
        torch.cuda.empty_cache()
        print(f"  chunk {c0} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(f"{out_dir}/seed{seed}.npz", **{k: np.concatenate(v) for k, v in acc.items()})
    json.dump(dict(seed=seed, env=ENV, device=se.DEV, hp=hp, sec=round(time.time() - t0, 1)),
              open(f"{out_dir}/seed{seed}.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sens", "tune", "h3"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"sens": lambda: run_sens(a.seed), "tune": run_tune, "h3": lambda: run_h3(a.seed)}[a.mode]()
