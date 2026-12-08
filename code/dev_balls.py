"""Development check for the second environment (prereg_addendum.md, section A):
calibration-split streams with data seed 900 only. Reports raw-surprise ratios B/A and a
quick detection sanity check of the seed-0 model. Usage: AMII_ENV=balls python dev_balls.py"""
import json, os
import numpy as np
import stream_eval as se

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = json.load(open(f"{ROOT}/code/config_balls.json"))
T, cps, R = cfg["T"], tuple(cfg["change_points"]), cfg["hp"]["R"]
tau, tau2 = cfg["tau_step"], cfg["tau2_step"]
model = se.load_model(f"{ROOT}/results/models_balls/jepa_seed0.pt")
P0 = se.head_params(model)
null = se.stream_scores(model, P0, 900, 300, T, "cal", "A", 0.0, None)
nx, _ = se.relative(null, R)
rng = np.random.default_rng(0)
cal = se.calibrate(nx[:200], 0.05, 3, 1.0, rng, R)
an = se.run_detector(se.make_detector("conf", 100, cal, 3), nx[200:], R)[:, R:]
print("raw surprise A (median):", float(np.median(null[:, R:])), " null open rate a=.05 (100 streams):", an.mean())
for th in cfg["g_secondary"][:1] + [cfg["g_primary"]] + cfg["g_secondary"][1:]:
    s = se.stream_scores(model, P0, 901, 100, T, "cal", "ABA", th, cps)
    a1, b, a2 = (np.median(s[:, R:tau], 1), np.median(s[:, tau:tau2], 1), np.median(s[:, tau2:], 1))
    x, _ = se.relative(s, R)
    al = se.run_detector(se.make_detector("conf", len(x), cal, 3), x, R)
    post = al[:, tau:tau2]
    hit = post.any(1)
    d = np.where(hit, post.argmax(1), tau2 - tau)
    print(f"theta {th}: median B/A {np.median(b / a1):.2f}  A2/A1 {np.median(a2 / a1):.2f}  "
          f"gate a=.05 median delay {np.median(d):.1f} miss {1 - hit.mean():.2f}")
