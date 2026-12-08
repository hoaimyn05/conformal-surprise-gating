# Changes to files after a lock

The study has three locks:

| Lock file | Time (UTC+7, December 2026) | Locked before |
|---|---|---|
| `code/prereg_lock.txt` | 07 Dec, 03:20 | the confirmatory Moving MNIST runs |
| `code/prereg_addendum_lock.txt` | 07 Dec, 11:39, plus Note B4 at 11:43 | any test stream of the second environment and the exploratory runs |
| `code/prereg_addendum2_lock.txt` | 07 Dec, 21:50 | the revision-round analyses |
| `code/prereg_addendum3_lock.txt` | 08 Dec, 22:54 | the robustness checks requested in review |

All files listed in `prereg_addendum2_lock.txt` and `prereg_addendum3_lock.txt` match their hashes. The analysis script of addendum 3, `analysis_robust.py`, was written after the lock but follows the analyses specified in `prereg_addendum3.md`. Some files listed in the two earlier locks were edited afterwards, so their current hashes no longer match those locks. This note lists every such file, what changed and when.

The edit history was reconstructed from the session log of the work. For `analysis.py` and `variants.py`, the exact locked versions were rebuilt and are stored in `prereg_history/`. Their SHA-256 hashes match the lock files byte for byte. You can check this yourself:

```bash
sha256sum prereg_history/*
diff --strip-trailing-cr prereg_history/analysis.py.locked_2026-12-07T03-20 code/analysis.py
```

No change listed below alters a hypothesis, a threshold, a metric definition, a statistical test, a hyper-parameter, or the generation of any test stream.

## Lock 1 (`prereg_lock.txt`)

These files still match the lock: `prereg.md`, `config.json` and `model.py`.

**`run_main.py`** was edited between 03:20 and 03:33, before the first confirmatory seed started. Three engineering changes were made:

1. A retry wrapper for CUDA out-of-memory errors was added, because the GPU was shared with other jobs.
2. The stream generator was replaced by a per-chunk loader. The loader uses the same data seeds (`seed*1000 + c0`) and the same chunk size (20) as `stream_eval.iter_chunks`, so the stream sets are identical.
3. A per-seed lock file was added, so that two runner processes could share the list of seeds.

On 07 Dec at about 11:22, after all five Moving MNIST seeds had finished (the last at 05:12), the file was extended for the second environment. That version is the one recorded in the addendum lock.

**`stream_eval.py` and `data.py`** were not edited until all Moving MNIST confirmatory runs had finished. They were then extended for the second environment and for the exploratory gradual shift. The new `ramp` argument of `make_streams` defaults to 0, which reproduces the abrupt shift exactly. Both files were locked again in `prereg_addendum_lock.txt`.

**`analysis.py`** was edited between 03:22 and 04:38, while the confirmatory runs were in progress. Two of the edits came after partial results had been inspected (seed 0 first, then seeds 0, 1 and 4). The edits were:

- command-line arguments for the input folder, the output folder and the configuration file;
- the code that writes the LaTeX tables;
- figure layout: size, legend position, and an edge-aware five-step moving average used only for plotting;
- an example-stream figure;
- two exploratory quantities, each marked as not pre-registered in the code: the error in an early and a late window of the return segment, and the revert latency.

The computation of H1 to H5 is identical to the locked version. This covers the bootstrap intervals, the Wilcoxon tests, the TOST for H1, the intersection-union test for H4, the Holm correction and the verdict rule. Both versions were run on the same raw outputs of the five seeds. They gave identical H1 to H5 entries in `summary.json`: the same estimates, intervals, p-values and verdicts.

## Addendum lock (`prereg_addendum_lock.txt`)

**`prereg_addendum.md`** has two hashes in this lock file. The first is from 11:39. The second was taken at 11:43, after Note B4 was appended, and the current file matches the second hash. Note B4 adds the exploratory continuous-adaptation variant, and it was written before that variant was run.

**`variants.py`** was later extended for addendum 2. The extension only appends new functions for the budget-matched schedules. The `gate_cont` variant is unchanged, as the diff against `prereg_history/variants.py.locked_2026-12-07T11-43` shows. The extended file is locked in `prereg_addendum2_lock.txt`.

**`analysis_extra.py`** was edited after the lock, between 11:48 and 12:35. The edits only report exploratory analyses:

- code to summarise the continuous variant and the conformal CUSUM, written while the variant runs were still in progress;
- shorter row labels;
- an added A1 column in the tables.

This file contains no confirmatory analysis.
