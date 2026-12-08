"""LaTeX rows from results/audit.json (addendum 2, exploratory).
Writes paper/tables/adwin099_{env}.tex (row for Table 3) and paper/supp/tab_*.tex."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = json.load(open(f"{ROOT}/results/audit.json"))
os.makedirs(f"{ROOT}/paper/supp", exist_ok=True)
ENVN = {"mnist": "Moving MNIST", "balls": "Bouncing balls"}
AL = ["a0.01", "a0.05"]
pc = lambda v, d=2: f"{100 * v:.{d}f}"


def w(name, rows):
    open(name, "w", encoding="utf8").write("\n".join(rows) + "\n")


# ---- standard ADWIN (delta = 0.99) row for the detection table; independent of alpha
for env in A:
    g = A[env]["a0.01"]["agg"]["adwin099"]
    cell = f"{g['fa']:.4f} & {g['median_delay']:.1f} & {100 * g['miss']:.1f} & -- & --"
    w(f"{ROOT}/paper/tables/adwin099_{env}.tex",
      [rf"ADWIN, $\delta=0.99^\dagger$ & {cell} & {cell} \\"])

# ---- S1 calibration audit of the base gate on stationary streams
rows = []
for env in A:
    rows.append(rf"\multicolumn{{3}}{{@{{}}l}}{{\emph{{{ENVN[env]}}}}}\\")
    G = {a: A[env][a]["agg"] for a in AL}
    def line(lbl, f):
        rows.append(f"{lbl} & {f(G['a0.01'])} & {f(G['a0.05'])} \\\\")
    line(r"Open-step rate, \% (seed min--max)",
         lambda g: f"{pc(g['open_rate']['mean'])} ({pc(g['open_rate']['min'])}--{pc(g['open_rate']['max'])})")
    line(r"Alarm episodes per monitored step, \%", lambda g: pc(g["episode_rate"]["mean"]))
    line(r"Streams with $\ge1$ alarm, \%", lambda g: pc(g["frac_streams_alarm"]["mean"], 1))
    line(r"Per-stream open-step rate, median / 90th / 99th pct., \%",
         lambda g: " / ".join(pc(v, 1) for v in g["per_stream_rate_q"]))
    line(r"No alarm in first 40 / 80 / 160 / 320 monitored steps, \%",
         lambda g: " / ".join(pc(v, 0) for v in g["survival"]))
    for n in [250, 500]:
        line(rf"Same-generator split, $n={n}$: mean (5th--95th pct.), \%",
             lambda g, n=n: f"{pc(g[f'same_gen_n{n}']['mean'])} ({pc(g[f'same_gen_n{n}']['p5'])}--"
                            f"{pc(g[f'same_gen_n{n}']['p95'])})")
    rows.append(r"\midrule")
rows.pop()
w(f"{ROOT}/paper/supp/tab_calib.tex", rows)

# ---- S2 false activations before the change (steps R..tau-1)
NAMES = {"gate": "Conformal gate + memory", "gate_nomem": "Conformal gate, no memory",
         "cusum": "CUSUM gate + memory", "adwin": r"ADWIN gate + memory (heuristic $\delta$)"}
rows = []
for env in A:
    rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{ENVN[env]}}}}}\\")
    for m, nm in NAMES.items():
        c = []
        for a in AL:
            f = A[env][a]["agg"][f"fa_{m}"]
            c.append(f"{pc(f['active_frac'], 1)} & {f['activations']:.2f} & {pc(f['frac_streams'], 1)}")
        rows.append(f"{nm} & {c[0]} & {c[1]} \\\\")
    rows.append(r"\midrule")
rows.pop()
w(f"{ROOT}/paper/supp/tab_falseact.tex", rows)

# ---- S3 persistence ablation k and standard ADWIN
rows = []
for env in A:
    rows.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{ENVN[env]}}}}}\\")
    for key, nm in [("k1", "Conformal gate, $k=1$"), ("k3", "Conformal gate, $k=3$"),
                    ("k5", "Conformal gate, $k=5$"), ("adwin099", r"ADWIN, $\delta=0.99$")]:
        c = []
        for a in AL:
            g = A[env][a]["agg"][key]
            c.append(f"{g['fa']:.4f} & {g['median_delay']:.1f} & {pc(g['miss'], 1)}")
        rows.append(f"{nm} & {c[0]} & {c[1]} \\\\")
    rows.append(r"\midrule")
rows.pop()
w(f"{ROOT}/paper/supp/tab_kablation.tex", rows)
print("ok")
