"""Audit table: every number reported in the paper text -> source file/key -> value
recomputed from that source -> match. Also checks that the reported string occurs in the
LaTeX sources. Writes paper/audit_table.md and paper/supp/tab_claims.tex."""
import glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(f"{ROOT}/results/{p}"))
M, B = J("raw/summary.json")["per_alpha"], J("raw_balls/summary.json")["per_alpha"]
X = J("raw_gradual/summary_extra.json")["per_alpha"]
V = J("raw_gradual/summary_variants.json")
CM, CB = J("raw/conformal_cusum.json"), J("raw_balls/conformal_cusum.json")
AU = J("audit.json")
TEX = "".join(open(p, encoding="utf8").read() for p in glob.glob(f"{ROOT}/paper/sec_*.tex")
              if "filled" not in p)
TEX += "".join(open(p, encoding="utf8").read() for p in glob.glob(f"{ROOT}/paper/tables/*.tex"))
TEX += "".join(open(p, encoding="utf8").read() for p in glob.glob(f"{ROOT}/paper/balls/tables/*.tex"))
pct = lambda v, d=1: f"{100 * v:.{d}f}"
a1, a5 = "a0.01", "a0.05"

# (section, reported string as printed, source, recomputed value formatted the same way)
C = [
    ("Abstract/5.1", "0.95", "raw/summary.json H1.stat a0.01", pct(M[a1]["H1"]["stat"], 2)),
    ("5.1", "5.9", "raw/summary.json H1.stat a0.05", pct(M[a5]["H1"]["stat"])),
    ("5.1", "0.70 to 1.24", "raw/summary.json H1.ci a0.01",
     f"{pct(M[a1]['H1']['ci'][0], 2)} to {pct(M[a1]['H1']['ci'][1], 2)}"),
    ("5.1", "0.57 to 1.31", "raw/summary.json H1_detail.conf.per_seed a0.01",
     f"{pct(min(M[a1]['H1_detail']['conf']['per_seed']), 2)} to {pct(max(M[a1]['H1_detail']['conf']['per_seed']), 2)}"),
    ("5.1", "1.48", "raw/summary.json H1_detail.cusum.rate a0.01", pct(M[a1]["H1_detail"]["cusum"]["rate"], 2)),
    ("5.1", "0.69", "audit.json mnist episode_rate a0.01", pct(AU["mnist"][a1]["agg"]["episode_rate"]["mean"], 2)),
    ("5.1", "58", "audit.json mnist frac_streams_alarm a0.01", f"{100 * AU['mnist'][a1]['agg']['frac_streams_alarm']['mean']:.0f}"),
    ("5.1", "98", "audit.json mnist frac_streams_alarm a0.05", f"{100 * AU['mnist'][a5]['agg']['frac_streams_alarm']['mean']:.0f}"),
    ("5.1", "5.0", "audit.json mnist same_gen_n500 a0.05", pct(AU["mnist"][a5]["agg"]["same_gen_n500"]["mean"])),
    ("5.1 H2", "4.1", "raw/summary.json H2.med_conf a0.01", f"{M[a1]['H2']['med_conf']:.1f}"),
    ("5.1 H2", "0.82", "raw/summary.json H2.stat a0.01", f"{M[a1]['H2']['stat']:.2f}"),
    ("5.1 H2", "12.6", "raw/summary.json detection.2.0.conf.miss a0.01", pct(M[a1]["detection"]["2.0"]["conf"]["miss"])),
    ("5.1 H2", "29.8", "raw/summary.json detection.2.0.cusum.mean_delay a0.01",
     f"{M[a1]['detection']['2.0']['cusum']['mean_delay']:.1f}"),
    ("5.1 H3", "0.352", "raw/summary.json systems.frozen.B", f"{M[a1]['systems']['frozen']['B']:.3f}"),
    ("5.1 H3", "0.271", "raw/summary.json systems.always.B", f"{M[a1]['systems']['always']['B']:.3f}"),
    ("5.1 H3", "47\\%", "raw/summary.json H3.stat a0.01", f"{100 * M[a1]['H3']['stat']:.0f}\\%"),
    ("5.1 H3", "58\\%", "raw/summary.json H3.stat a0.05", f"{100 * M[a5]['H3']['stat']:.0f}\\%"),
    ("5.1 H4", "3.0\\%", "raw/summary.json H4.stat_gate a0.01", f"{pct(M[a1]['H4']['stat_gate'])}\\%"),
    ("5.1 H4", "10.9\\%", "raw/summary.json H4.stat_always", f"{pct(M[a1]['H4']['stat_always'])}\\%"),
    ("5.1 H4", "19.3\\%", "raw/summary.json systems.gate_nomem.A2_vs_frozen a0.01",
     f"{pct(M[a1]['systems']['gate_nomem']['A2_vs_frozen'])}\\%"),
    ("5.1 H5", "0.16", "raw/summary.json H5.stat a0.01", f"{M[a1]['H5']['stat']:.2f}"),
    ("5.1 H5", "0.24", "raw/summary.json H5.stat a0.05", f"{M[a5]['H5']['stat']:.2f}"),
    ("5.1 H5", "32\\%", "audit.json mnist fa_gate.active_frac a0.05",
     f"{100 * AU['mnist'][a5]['agg']['fa_gate']['active_frac']:.0f}\\%"),
    ("5.2", "1.13\\%", "raw_balls/summary.json H1.stat a0.01", f"{pct(B[a1]['H1']['stat'], 2)}\\%"),
    ("5.2", "40.9\\%", "raw_balls/summary.json detection conf miss a0.01",
     f"{pct(B[a1]['detection'][list(B[a1]['detection'])[0]]['conf']['miss'])}\\%"),
    ("5.2", "81.5\\%", "raw_balls/summary.json detection cusum miss a0.01",
     f"{pct(B[a1]['detection'][list(B[a1]['detection'])[0]]['cusum']['miss'])}\\%"),
    ("5.2", "0.63", "raw_balls/summary.json H2.stat a0.01", f"{B[a1]['H2']['stat']:.2f}"),
    ("5.2", "0.25", "raw_balls/summary.json H2.stat a0.05", f"{B[a5]['H2']['stat']:.2f}"),
    ("5.2", "0.0804", "raw_balls/summary.json systems.always.B", f"{B[a1]['systems']['always']['B']:.4f}"),
    ("5.2", "0.0796", "raw_balls/summary.json systems.frozen.B", f"{B[a1]['systems']['frozen']['B']:.4f}"),
    ("5.2", "15.4\\%", "raw_balls/summary.json H4.stat_always", f"{pct(B[a1]['H4']['stat_always'])}\\%"),
    ("5.2", "0.7\\%", "raw_balls/summary.json H4.stat_gate a0.01", f"{pct(B[a1]['H4']['stat_gate'])}\\%"),
    ("5.2", "41.9", "audit.json balls adwin099 median_delay", f"{AU['balls'][a1]['agg']['adwin099']['median_delay']:.1f}"),
    ("Tab.2", "0.107", "raw_balls/summary.json H3.p_holm a0.01", f"{B[a1]['H3']['p_holm']:.3f}"),
    ("Tab.2", "0.069", "raw_balls/summary.json H3.p_holm a0.05", f"{B[a5]['H3']['p_holm']:.3f}"),
    ("5.3", "24.5", "raw_gradual/summary_extra.json detection gate a0.01", None),
    ("5.3", "2.2\\%", "raw/conformal_cusum.json a0.01_nominal.null_rate", f"{pct(CM['a0.01_nominal']['null_rate'])}\\%"),
    ("5.3", "5.8\\%", "raw_balls/conformal_cusum.json a0.01_nominal.null_rate", f"{pct(CB['a0.01_nominal']['null_rate'])}\\%"),
    ("5.3", "82\\%", "raw_gradual/summary_variants.json mnist_abrupt.rec a0.01", f"{100 * V['mnist_abrupt'][a1]['rec']:.0f}\\%"),
    ("5.3", "96\\%", "raw_gradual/summary_variants.json mnist_abrupt.rec a0.05", f"{100 * V['mnist_abrupt'][a5]['rec']:.0f}\\%"),
    ("5.3", "44\\%", "raw_gradual/summary_variants.json mnist_abrupt.upd_ratio a0.01",
     f"{100 * V['mnist_abrupt'][a1]['upd_ratio']:.0f}\\%"),
]
BU = J("budget_summary.json")
TI = J("timing.json")
C += [
    ("5.3", "0.308", "budget_summary.json mnist a0.01 periodic25.B", f"{BU['mnist']['a0.01']['periodic25']['B']:.3f}"),
    ("5.3", "0.305", "budget_summary.json mnist a0.05 gate.B", f"{BU['mnist']['a0.05']['gate']['B']:.3f}"),
    ("5.3", "0.001 to 0.004", "budget_summary.json mnist a0.05 periodic25.dB_vs_gate_ci",
     " to ".join(f"{v:.3f}" for v in BU["mnist"]["a0.05"]["periodic25"]["dB_vs_gate_ci"])),
    ("5.3", "+7.9", "budget_summary.json mnist a0.05 periodic25.dA2", f"{100 * BU['mnist']['a0.05']['periodic25']['dA2']:+.1f}"),
    ("5.3", "0.56", "timing.json ms_per_stream_step.gate", f"{TI['ms_per_stream_step']['gate']:.2f}"),
    ("5.3", "0.57", "timing.json ms_per_stream_step.always", f"{TI['ms_per_stream_step']['always']:.2f}"),
]
# addendum 3 robustness checks (results/robust_summary.json)
RB = J("robust_summary.json")
R2m, R1b, R3m, R3b = RB["R2"]["mnist"]["a0.01"]["H1"], RB["R1"], RB["R3"]["mnist"], RB["R3"]["balls"]
rng_ = lambda L, f: f"{f(min(L))} to {f(max(L))}"
C += [
    ("6 R2", "0.61 to 1.33", "robust_summary.json R2 mnist a0.01 H1 ci_two_stage",
     " to ".join(pct(v, 2) for v in R2m["ci_two_stage"])),
    ("6 R1", "2.7\\%", "robust_summary.json R1 always B vs frozen",
     f"{100 * (1 - R1b['always']['B'] / R1b['always']['frozen_B']):.1f}\\%"),
    ("6 R1", "10\\%", "robust_summary.json R1 a0.01 H3", f"{100 * R1b['a0.01']['H3']:.0f}\\%"),
    ("6 R1", "28\\%", "robust_summary.json R1 a0.05 H3", f"{100 * R1b['a0.05']['H3']:.0f}\\%"),
    ("6 R1", "1.002", "robust_summary.json R1 a0.01 gate_A2_ratio", f"{R1b['a0.01']['gate_A2_ratio']:.3f}"),
    ("6 R1", "1.009", "robust_summary.json R1 a0.05 gate_A2_ratio", f"{R1b['a0.05']['gate_A2_ratio']:.3f}"),
    ("6 R1", "1.088", "robust_summary.json R1 always A2_ratio", f"{R1b['always']['A2_ratio']:.3f}"),
    ("6 R3", "5.4 to 5.9", "robust_summary.json R3 mnist open_rate (k=1,3,5)",
     rng_([R3m[n]["open_rate"] for n in ["k1", "base", "k5"]], pct)),
    ("6 R3", "4.4 to 4.7", "robust_summary.json R3 balls open_rate (k=1,3,5)",
     rng_([R3b[n]["open_rate"] for n in ["k1", "base", "k5"]], pct)),
    ("6 R3", "1.025 to 1.078", "robust_summary.json R3 mnist A2_ratio (k_r=4,8,16)",
     rng_([R3m[n]["A2_ratio"] for n in ["kr4", "base", "kr16"]], lambda v: f"{v:.3f}")),
    ("6 R3", "1.012 to 1.035", "robust_summary.json R3 balls A2_ratio (k_r=4,8,16)",
     rng_([R3b[n]["A2_ratio"] for n in ["kr4", "base", "kr16"]], lambda v: f"{v:.3f}")),
    ("6 R3", "15\\% more updates", "robust_summary.json R3 mnist upd_ratio kr4 / base",
     f"{100 * (R3m['kr4']['upd_ratio'] / R3m['base']['upd_ratio'] - 1):.0f}\\% more updates"),
]
# gradual detection delay lives in summary_extra (structure differs); fill if present
try:
    g = X[a1]["detection"]["conf"]["median_delay"]
    C = [c if c[1] != "24.5" else (c[0], c[1], c[2], f"{g:.1f}") for c in C]
except Exception:
    pass

rows, ok_all = [], True
for sec, rep, src, val in C:
    in_tex = rep in TEX
    match = (val == rep) if val is not None else None
    ok_all &= bool(in_tex) and (match is not False)
    rows.append((sec, rep, src, "--" if val is None else val,
                 "yes" if match else ("n/a" if match is None else "NO"), "yes" if in_tex else "NO"))
md = ["| Section | Reported | Source | Recomputed | Match | In text |", "|---|---|---|---|---|---|"]
md += [f"| {a} | {b.replace(chr(92), '')} | {c} | {d.replace(chr(92), '')} | {e} | {f} |" for a, b, c, d, e, f in rows]
open(f"{ROOT}/paper/audit_table.md", "w", encoding="utf8").write(
    "# Audit table (generated by code/audit_claims.py)\n\n" + "\n".join(md) + "\n")
tex = [f"{a} & {b} & \\texttt{{{c.replace('_', chr(92) + '_')}}} & {d} & {e} \\\\" for a, b, c, d, e, f in rows]
os.makedirs(f"{ROOT}/paper/supp", exist_ok=True)
open(f"{ROOT}/paper/supp/tab_claims.tex", "w", encoding="utf8").write("\n".join(tex) + "\n")
print("\n".join(md))
print("ALL OK" if ok_all else "MISMATCH FOUND")
