"""Addendum 2: wall-clock cost of the decision mechanisms (exploratory).
Seed-0 Moving MNIST model, one chunk of 20 abrupt test streams processed together (as in
all experiments), alpha = 0.05. Times are GPU-synchronised wall-clock seconds for the
per-step system loop, excluding the shared encoder pass, median of 3 repetitions after
one warm-up. Usage: python timing.py -> results/timing.json"""
import json, os, time
import numpy as np
import torch
import stream_eval as se
from data import make_streams
from variants import run_system_cont, run_system_sched, schedule_times

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = json.load(open(f"{ROOT}/code/config.json"))
T, cps, hp, R = cfg["T"], tuple(cfg["change_points"]), cfg["hp"], cfg["hp"]["R"]
model = se.load_model(f"{ROOT}/results/models/jepa_seed0.pt")
P0 = se.head_params(model)
raw = np.load(f"{ROOT}/results/raw/seed0.npz")
cal_x, _ = se.relative(raw["cal_score"].astype(np.float64), R)
rng = np.random.default_rng(1000)
cals = {al: se.calibrate(cal_x, al, hp["k"], cfg["cusum_kappa"], rng, R, adwin_grid=cfg["adwin_grid"])
        for al in cfg["alphas"]}
cal = cals[0.05]
d = make_streams(cfg["data_seeds"]["shift"] * 1000, 20, T, "test", "ABA", cfg["g_primary"], cps)


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timeit(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        sync(); t = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t)
    return float(np.median(ts))


out = {"device": se.DEV, "gpu": torch.cuda.get_device_name(0) if se.DEV == "cuda" else None,
       "torch": torch.__version__, "n_streams": 20, "T": T, "note": "GPU shared with other jobs"}
H, Y = se.encode(model, d["frames"])
out["encode_s"] = timeit(lambda: se.encode(model, d["frames"]))
s0 = se.mse(se.base_pred(H, P0), Y)
out["base_scoring_s"] = timeit(lambda: se.mse(se.base_pred(H, P0), Y))
tm = schedule_times("periodic", 20, T, R, 9, np.random.default_rng(0))
runs = {
    "frozen": lambda: se.run_system("frozen", H, Y, P0, None, hp, s0=s0),
    "always": lambda: se.run_system("always", H, Y, P0, None, hp, s0=s0),
    "gate": lambda: se.run_system("gate", H, Y, P0, cal, hp, s0=s0),
    "cusum": lambda: se.run_system("cusum", H, Y, P0, cal, hp, s0=s0),
    "gate_cont": lambda: run_system_cont(H, Y, P0, cal, hp, s0),
    "periodic25": lambda: run_system_sched(H, Y, P0, cal, hp, s0, tm),
}
out["system_loop_s"] = {}
for k, f in runs.items():
    out["system_loop_s"][k] = timeit(f)
    print(k, out["system_loop_s"][k], flush=True)
out["ms_per_stream_step"] = {k: 1000 * v / (20 * T) for k, v in out["system_loop_s"].items()}
json.dump(out, open(f"{ROOT}/results/timing.json", "w"), indent=1)
print(json.dumps(out, indent=1))
