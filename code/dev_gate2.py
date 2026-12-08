import numpy as np, stream_eval as se
R = 40
cal, _ = se.relative(np.load('../results/dev_cal.npy'), R)
null, _ = se.relative(np.load('../results/dev_null.npy'), R)
rng = np.random.default_rng(0)
for g in [1.0, 2.0]:
    s, _ = se.relative(np.load(f'../results/dev_shift_g{g}.npy'), R)
    for alpha in [0.01, 0.05]:
        row = []
        for k in [1, 3, 5, 8]:
            c = se.calibrate(cal, alpha, k, 0.5, rng, R)
            al = se.run_detector(se.PersistGate(100, c["qk"], k), s, R); an = se.run_detector(se.PersistGate(100, c["qk"], k), null, R)
            post = al[:, 120:240]; hit = post.any(1); d = np.where(hit, post.argmax(1), 120)
            row.append(f"k{k}: fa {an[:,R:].mean():.3f} preB {al[:,R:120].mean():.3f} med {np.median(d):.0f} miss {1-hit.mean():.2f} openB {post.mean():.2f}")
        for kap in [0.25, 0.5, 1.0]:
            c = se.calibrate(cal, alpha, 3, kap, rng, R); cu = c["cusum"]
            al = se.run_detector(se.Cusum(100, cu["mu"], cu["sd"], kap, cu["h"]), s, R)
            an = se.run_detector(se.Cusum(100, cu["mu"], cu["sd"], kap, cu["h"]), null, R)
            post = al[:, 120:240]; hit = post.any(1); d = np.where(hit, post.argmax(1), 120)
            row.append(f"CUSUM k={kap}: h {cu['h']:.1f} fa {an[:,R:].mean():.3f} med {np.median(d):.0f} miss {1-hit.mean():.2f}")
        print(f"g={g} a={alpha}\n  " + "\n  ".join(row), flush=True)
