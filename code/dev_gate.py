"""Dev pilot: detection power of persistence gate vs CUSUM on dev streams (no test data)."""
import sys, numpy as np, stream_eval as se
T, CPS = 363, (122, 242)
model = se.load_model(sys.argv[1]); W0, b0 = se.head_params(model)
cal = se.stream_scores(model, W0, b0, 7001, 300, T, "cal", "A", 0.0, None)
null = se.stream_scores(model, W0, b0, 7003, 100, T, "cal", "A", 0.0, None)
np.save("../results/dev_cal.npy", cal); np.save("../results/dev_null.npy", null)
rng = np.random.default_rng(0)
for g in [float(x) for x in sys.argv[2].split(",")]:
    s = se.stream_scores(model, W0, b0, 7002, 100, T, "cal", "ABA", g, CPS)
    np.save(f"../results/dev_shift_g{g}.npy", s)
    for alpha in [0.01, 0.05]:
        row = []
        for k in [1, 3, 5, 8, 12]:
            c = se.calibrate(cal, alpha, k, 0.5, rng)
            for name, det in [("conf", se.PersistGate(100, c["qk"], k))]:
                al = se.run_detector(det, s); an = se.run_detector(se.PersistGate(100, c["qk"], k), null)
                post = al[:, 120:240]; hit = post.any(1); d = np.where(hit, post.argmax(1), 120)
                row.append(f"k{k}: fa {an.mean():.3f} med {np.median(d):.0f} miss {1-hit.mean():.2f} openB {post.mean():.2f}")
        c = se.calibrate(cal, alpha, 3, 0.5, rng); cu = c["cusum"]
        al = se.run_detector(se.Cusum(100, cu["mu"], cu["sd"], 0.5, cu["h"]), s)
        an = se.run_detector(se.Cusum(100, cu["mu"], cu["sd"], 0.5, cu["h"]), null)
        post = al[:, 120:240]; hit = post.any(1); d = np.where(hit, post.argmax(1), 120)
        row.append(f"CUSUM: fa {an.mean():.3f} med {np.median(d):.0f} miss {1-hit.mean():.2f}")
        print(f"g={g} a={alpha}\n  " + "\n  ".join(row), flush=True)
