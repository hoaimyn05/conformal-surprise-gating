# Pre-registration addendum 3: robustness checks requested in review (exploratory)

Written on 08 Dec 2026, before any of the runs below. Everything here is exploratory. The
confirmatory results (H1 to H5, both environments) and their verdicts are not changed.

## R1. H3 on the bouncing balls with an environment-specific learning rate and window

The confirmatory H3 on the balls is not interpretable, because with the learning rate and
window copied from Moving MNIST always-adapt did not reduce the regime-B error.

- Tuning follows the Moving MNIST procedure: a development model (balls, training seed 99,
  same recipe, 8000 steps), 100 development streams from the calibration split with data
  seed 902 (never used for testing), always-adapt only.
- Grid: lr in {3e-4, 1e-3, 3e-3, 1e-2} x W in {16, 32, 64}. Selection: the lowest mean
  regime-B error of always-adapt. Ties go to the smaller lr.
- Test: seeds 0 to 4, the confirmatory balls test streams, thresholds reproduced exactly as
  in the confirmatory run. Always-adapt and gate+memory (both alpha) are re-run with the
  selected lr and W, everything else unchanged.
- Report: the H3 ratio with the confirmatory bootstrap and Wilcoxon procedure (unadjusted
  p), plus the return-segment ratio and the update ratio. If always-adapt still does not
  reduce the B error, H3 stays not interpretable and we say so.

## R2. Seed-level uncertainty

All seeds share the same 200 test streams. For H1 to H5 we add a two-stage bootstrap
(resample the 5 seeds with replacement, then resample the 200 streams, 10,000 resamples)
from the existing raw outputs, and report per-seed estimates. No new runs.

## R3. Sensitivity to k and k_r

At alpha = 0.05, in both environments, seeds 0 to 4, confirmatory test streams: the gate +
memory with k in {1, 5} (k_r = 8) and with k_r in {4, 16} (k = 3), one change at a time;
k = 3, k_r = 8 is the confirmatory configuration. For each k the threshold is recalibrated
with the same procedure and the same random calibration steps. Report: open-step rate on
stationary streams, median detection delay and misses, recovered fraction, return-segment
error relative to frozen, update ratio.

## Not done

A planning/control task with success rates and a third environment with real video need a
new action-conditioned model and are left as limitations.
