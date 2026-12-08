"""Dev pilot of the full adaptive systems (dev seed 99, dev streams from the cal split)."""
import sys, json, time, numpy as np, torch, stream_eval as se
T, CPS, R = 363, (122, 242), 40
model = se.load_model("../results/models/jepa_seed99.pt"); P0 = se.head_params(model)
cal_x, _ = se.relative(np.load("../results/dev_cal.npy"), R)
hpv = json.loads(sys.argv[1])
alphas = [float(x) for x in sys.argv[3].split(",")]
rng = np.random.default_rng(0)
grid = [0.001, 0.01, 0.1, 0.5, 0.99, 2, 4, 6, 8, 10, 12, 14, 16, 18]
cals = {a: se.calibrate(cal_x, a, hpv["k"], hpv["kappa"], rng, R, adwin_grid=grid) for a in alphas}
for a in alphas: print(a, "adwin rates", cals[a]["adwin_rates"], "delta", cals[a]["adwin_delta"])
res = {}
t0 = time.time()
for c0, H, Y in se.iter_chunks(model, 7002, int(sys.argv[2]), T, "cal", "ABA", 2.0, CPS):
    s0 = se.mse(se.base_pred(H, P0), Y)
    for m in ["frozen", "always"]:
        r = se.run_system(m, H, Y, P0, None, hpv, s0=s0); res.setdefault(m, []).append((r["err"], r["updates"]))
    for a in alphas:
        for m in sys.argv[4].split(","):
            t1 = time.time(); r = se.run_system(m, H, Y, P0, cals[a], hpv, s0=s0); res.setdefault(f"{m}@{a}", []).append((r["err"], r["updates"])); print(m, a, round(time.time()-t1,1), flush=True)
    print("chunk", c0, time.time() - t0, flush=True)
E = {k: np.concatenate([x[0] for x in v]) for k, v in res.items()}
U = {k: np.concatenate([x[1] for x in v]) for k, v in res.items()}
F, A = E["frozen"], E["always"]
seg = lambda e, a, b: e[:, a:b].mean()
for k in E:
    e = E[k]
    rec = (seg(F, 120, 240) - seg(e, 120, 240)) / (seg(F, 120, 240) - seg(A, 120, 240))
    print(f"{k:18s} A1 {seg(e,0,120):.4f} B {seg(e,120,240):.4f} A2 {seg(e,240,360):.4f} | rec {rec:.2f} forget {seg(e,240,360)/seg(F,240,360)-1:+.3f} upd {U[k].mean():.1f} ratio {U[k].mean()/max(U['always'].mean(),1):.3f}")
