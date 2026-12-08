# Pre-registration addendum (written and locked 07/12/2026, before any test-stream run of the new experiments)

The original pre-registration (prereg.md, locked 07/12/2026 03:20) and its confirmatory
results on Moving MNIST are unchanged. This addendum adds one confirmatory replication and
three exploratory analyses. Its hash is recorded in prereg_addendum_lock.txt, together with
the hashes of the code and configuration files that the new runs use.

## A. Confirmatory replication in a second environment (bouncing balls, magnetic field)

* Environment (code/data_balls.py): 64x64 frames, three balls with random radius (3-7 px)
  and brightness (0.5-1), gravity 0.3 px/step^2 pointing down, elastic collisions with
  the walls and between balls (mass ~ area); streams start after 300 burn-in steps from
  the stationary distribution of regime A. Regime B switches on a uniform magnetic field:
  every ball's velocity is rotated by omega per step (sign random per stream). Primary
  omega = 10 deg/step; secondary omega = 5 and 20 deg/step (detection only). The field
  does no work, so the state distribution of A is restored after the return.
  The stream structure is the same: A [0,120), B [120,240), A [240,360) in monitored steps.
* Development history (dev seeds only, before this lock, no test stream generated):
  a tilting-box shift and a version without ball-ball collisions were discarded because
  the state distribution did not return to that of regime A after the shift (median
  surprise ratio A2/A1 of 2.7 and 1.4 on dev streams); see the docstring of data_balls.py.
* The world model is the same architecture, trained from scratch with the same recipe
  (8000 steps, 5 seeds) on regime-A clips of this environment.
* **No hyper-parameter is re-tuned.** config_balls.json copies every value of config.json
  (k, R, W, lr, burst, cooldown, k_revert, CUSUM kappa, ADWIN grid, n_cal, n_test, alphas,
  data seeds); only the environment and the shift magnitudes differ.
* Hypotheses H1-H5, metrics, thresholds, statistical tests, the Holm correction (within
  each alpha, over the five hypotheses) and the decision rule ("supported" = threshold met
  and Holm-adjusted p < 0.05) are exactly as in prereg.md. Every result is reported.
* Development check (allowed before the test runs, on calibration-split streams with data
  seed 900 only, never on test seeds): verify that the regime-B surprise of the seed-0
  model is visibly higher than in regime A. The only permitted change is to increase the
  shift magnitude (omega) if the median B/A ratio of raw surprise is below 1.1.
  No other change is permitted after this lock.

## B. Exploratory analyses (not confirmatory; no hypothesis tests, reported as such)

1. **Conformal CUSUM baseline** (code/conformal_cusum.py), after Vovk et al. (COPA 2021,
   2025): conformal p-values of the base surprise against the pooled calibration scores,
   mixture power betting function, CUSUM on the log test martingale. Two thresholds: the
   nominal ln(1/alpha) and the threshold calibrated with our one-value-per-stream
   procedure. Run offline on the saved scores of both environments. (On Moving MNIST
   this was run before this addendum was written, because it needs no new data; on the
   second environment it is run after the lock.)
2. **Gradual shift on Moving MNIST** (code/run_gradual.py): the acceleration ramps
   linearly from 0 to g = 2 over 40 frames after the change and back to 0 over 40 frames
   after the return; 200 new test streams (data seed 500), same models, the same
   calibration (reproduced exactly from the saved calibration scores), all systems. The
   run was launched a few minutes before this addendum was written; no output of it had
   been inspected at the time of the lock.
3. **Literature update**: related work is extended with sources found on 07/12/2026
   (changepoint-aware world models, conformal CUSUM, conditional conformal martingales,
   exchangeability failure of self-monitored test-time adaptation).

## Note B4 (added after the lock above, before running it; exploratory, post hoc)

4. **Variant 'gate_cont'** (code/variants.py, run_variant.py): the same conformal trigger,
   initial burst and regime memory, but while the adapted copy is active it takes one
   Adam step per time step instead of waiting for re-adaptation bursts. Motivated by the
   H3 shortfall of the confirmatory run, so it is post hoc and reported as exploratory,
   on the same test streams (abrupt and gradual Moving MNIST; abrupt second environment).
