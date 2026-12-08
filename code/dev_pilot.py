"""Development pilot on the dev seed (99) and dev streams drawn from the calibration digit
split. Used only to choose design hyper-parameters BEFORE the confirmatory run; none of
the test streams or confirmatory seeds are touched here."""
import sys, time
import numpy as np
import torch
import stream_eval as se

T = 363
CPS = (122, 242)
path = sys.argv[1]
what = sys.argv[2]
model = se.load_model(path)
P0 = se.head_params(model)
t0 = time.time()

if what == "signal":
    s_null = se.stream_scores(model, P0, 7001, 100, T, "cal", "A", 0.0, None)
    q99 = np.quantile(s_null, .99)
    print("null mean %.5f  sd %.5f  q99 %.5f" % (s_null.mean(), s_null.std(), q99))
    for g in [0.5, 1.0, 2.0]:
        s = se.stream_scores(model, P0, 7002, 100, T, "cal", "ABA", g, CPS)
        print("g=%.1f  A1 %.5f  B %.5f  A2 %.5f  frac B>q99 %.3f  min3>q99 %.3f" % (
            g, s[:, :120].mean(), s[:, 120:240].mean(), s[:, 240:].mean(),
            (s[:, 120:240] > q99).mean(),
            (np.minimum(np.minimum(s[:, 120:238], s[:, 121:239]), s[:, 122:240]) > q99).mean()))
    print("sec", time.time() - t0)

if what == "lr":
    g = float(sys.argv[3])
    lrs = [float(x) for x in sys.argv[4].split(",")]
    res = {lr: [] for lr in lrs}
    fro = []
    for c0, H, Y in se.iter_chunks(model, 7002, 60, T, "cal", "ABA", g, CPS):
        fro.append(se.run_system("frozen", H, Y, P0, None, None)["err"])
        for lr in lrs:
            hp = dict(W=32, lr=lr, burst=1, k_revert=3, cooldown=32, k=3, R=40)
            res[lr].append(se.run_system("always", H, Y, P0, None, hp)["err"])
        del H, Y
    f = np.concatenate(fro)
    print("frozen A1 %.5f B %.5f A2 %.5f A2[0:30] %.5f" % (f[:, :120].mean(), f[:, 120:240].mean(), f[:, 240:].mean(), f[:, 240:270].mean()))
    for lr in lrs:
        e = np.concatenate(res[lr])
        print("lr %.0e always A1 %.5f B %.5f A2 %.5f A2[0:30] %.5f  B-late %.5f" % (
            lr, e[:, :120].mean(), e[:, 120:240].mean(), e[:, 240:].mean(), e[:, 240:270].mean(), e[:, 200:240].mean()))
    print("sec", time.time() - t0)
