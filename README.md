# Conformally Calibrated Surprise Gating for Latent World Models

Code, configurations, pre-registration documents, trained checkpoints and result summaries for the paper

> H. M. Nguyen and T. Le. *Conformally Calibrated Surprise Gating for Adapting Latent World Models under Regime Shift.* Submitted to TAIMMA 2027.

Here is what the method does:

- A frozen latent world model of the JEPA type is monitored for surprise.
- A persistence statistic of the surprise is compared with a threshold set by split-conformal calibration. This bounds how often the gate opens on stationary data.
- When the gate opens, an adapted copy of the predictor tail is trained in short bursts.
- A regime memory reverts to the stored base model when the original regime returns.

## Repository layout

| Path | Content |
|---|---|
| `code/data.py`, `code/data_balls.py`, `code/envsel.py` | The two code-generated benchmarks. Regime-switching Moving MNIST is the default, and bouncing balls with a magnetic field is selected with `AMII_ENV=balls`. |
| `code/model.py`, `code/train_jepa.py` | The spatial JEPA world model and its training. |
| `code/stream_eval.py`, `code/run_main.py` | Calibration, the gate and the baselines (always-adapt, CUSUM, ADWIN), and the confirmatory experiment. |
| `code/analysis.py` | The pre-registered analysis: hypotheses H1 to H5, Holm correction, tables and figures. |
| `code/run_gradual.py`, `code/conformal_cusum.py`, `code/variants.py`, `code/run_variant.py`, `code/analysis_extra.py` | Exploratory analyses, pre-registered in the addendum before they were run. |
| `code/run_budget.py`, `code/analysis_budget.py`, `code/timing.py`, `code/audit.py` | Exploratory analyses from addendum 2: budget-matched schedules, wall-clock time and the calibration audit. |
| `code/run_robust.py`, `code/analysis_robust.py` | Robustness checks from addendum 3 (`code/prereg_addendum3.md`, locked before running): seed-level bootstrap, H3 on the bouncing balls with a learning rate and window tuned for that environment, and sensitivity to k and k_r. |
| `code/dev_*.py` | Development scripts. They ran only on development seeds and streams, before the lock. |
| `code/config.json`, `code/config_balls.json` | The locked configurations. |
| `code/prereg.md`, `code/prereg_addendum.md`, `code/prereg_addendum2.md` | The pre-registration and its two addenda. |
| `code/*_lock.txt` | SHA-256 hashes of the documents, code and configurations at each lock. |
| `prereg_history/` | Exact copies of two files as they were at a lock. See [PREREGISTRATION_NOTES.md](PREREGISTRATION_NOTES.md). |
| `results/models/`, `results/models_balls/` | JEPA checkpoints and training manifests: seeds 0 to 4, plus the development seeds 98 and 99 for Moving MNIST and the development seed 99 for the bouncing balls (addendum 3). |
| `results/raw*/` | Per-seed run manifests and the summary JSON files that the paper's tables are built from. |
| `results/audit.json`, `results/budget_summary.json`, `results/timing.json` | Summaries of the exploratory analyses. |

The per-stream raw outputs (`seed*.npz`, about 100 MB) are not stored here. Every number can be regenerated with the commands below.

## Data

The repository contains no dataset.

- **Moving MNIST streams** are generated on the fly from the public MNIST dataset, using the torchvision copy.
  - JEPA training uses MNIST training images 0 to 49,999.
  - Calibration streams use MNIST training images 50,000 to 59,999.
  - All test streams use the MNIST test set.
- **Bouncing-ball streams** are generated entirely by `code/data_balls.py`.
- Every stream set is fixed by the data seeds in the configuration files. This makes the change points exact and the streams reproducible.

To download MNIST once, into `data/` at the repository root:

```bash
python -c "import torchvision; torchvision.datasets.MNIST('data', train=True, download=True); torchvision.datasets.MNIST('data', train=False, download=True)"
```

## Setup

The results were produced with the following setup:

- Python 3.10, PyTorch 2.6.0 (CUDA 12.4), torchvision 0.21.0, NumPy 2.2.6, SciPy 1.15.3 and Matplotlib 3.10.9.
- One NVIDIA RTX 4060 Laptop GPU.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Reproducing the results

Run the commands from `code/`. For Moving MNIST, run each seed `s` from 0 to 4:

```bash
python train_jepa.py --seed s --steps 8000
python run_main.py --seed s
```

For the bouncing balls, run each seed `s` from 0 to 4:

```bash
AMII_ENV=balls python train_jepa.py --seed s --steps 8000
AMII_ENV=balls python run_main.py --seed s --config ../code/config_balls.json --out ../results/raw_balls
```

The trained checkpoints are already in `results/models*/`, so the training step can be skipped.

The exploratory runs use the following scripts. Prefix a command with `AMII_ENV=balls` to run it on the second environment where that applies.

- `run_gradual.py --seed s`
- `run_variant.py --seed s --kind abrupt|gradual`
- `run_budget.py --seed s`
- `conformal_cusum.py <raw_dir>`
- `timing.py`

The analysis writes tables and figures into a `paper/` folder:

```bash
python analysis.py ../results/raw ../paper
python analysis.py ../results/raw_balls ../paper/balls ../code/config_balls.json
python analysis_extra.py
python analysis_budget.py
python audit.py
```

The robustness checks of addendum 3 are run from `code/` as follows. The second command trains a development model for the bouncing balls (seed 99) and chooses the learning rate and window on development streams.

```bash
python run_robust.py sens --seed s; AMII_ENV=balls python run_robust.py sens --seed s
AMII_ENV=balls python train_jepa.py --seed 99 --steps 8000; AMII_ENV=balls python run_robust.py tune
AMII_ENV=balls python run_robust.py h3 --seed s
python analysis_robust.py
```

The generated tables keep the raw numbers. The paper reports H3 and the recovered fraction (Rec.) as N/A on the bouncing balls, because always-adapt did not reduce the error there. It also labels the grid-tuned ADWIN row "ADWIN, grid δ".

## Pre-registration

The hypotheses, metrics, tests and thresholds were fixed in `code/prereg.md` and locked before the confirmatory run. The second environment and the exploratory analyses were each locked in an addendum before any of their test streams was generated.

To check the hashes, run this from `code/`:

```bash
grep -E '^[0-9a-f]{64}' prereg_addendum2_lock.txt | sha256sum -c -
```

Some files were edited after an earlier lock. Every such change is listed in [PREREGISTRATION_NOTES.md](PREREGISTRATION_NOTES.md), with what changed and why. None of these changes alters a hypothesis, a threshold, a statistical test or the stream generation.

## License

MIT, see [LICENSE](LICENSE).
