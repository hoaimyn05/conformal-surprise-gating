# Pre-registration addendum 2 (revision round, locked before running any of it)

Context: an external revision checklist asked for budget-matched baselines, measured
wall-clock cost, a calibration / false-activation audit and a small ablation. All
analyses below are EXPLORATORY. They do not change the confirmatory hypotheses, their
thresholds, the Holm families or any reported confirmatory number. Test streams of
these analyses are the same streams already used (they are not a fresh holdout), so no
confirmatory claim is made from them.

## GPU runs (code/run_budget.py, code/timing.py, functions in code/variants.py)
1. Budget-matched schedule baselines on the abrupt test streams of both environments,
   5 seeds, both alpha (alpha only enters through the revert threshold q1):
   periodic and random bursts of B = 10 Adam steps, with budget caps fixed in advance at
   10% and 25% of always-adapt's 360 updates (3 and 9 bursts = 30 and 90 updates).
   Periodic: evenly spaced monitored steps. Random: distinct monitored steps drawn per
   stream from an RNG seeded 777+seed, independent of the data. Same tail, optimiser,
   window and regime memory (revert rule) as the gate; no detector, no re-trigger.
2. Burst-size ablation of the gate + memory: B in {5, 20} (B = 10 is the confirmatory
   setting); everything else unchanged.
3. Wall-clock timing (timing.py): seed-0 Moving MNIST model, 20 streams, alpha = 0.05,
   GPU-synchronised, median of 3 repetitions after a warm-up.

## Offline analyses on saved scores and traces (code/audit.py)
4. Calibration audit: open-step rate, alarm-episode rate (rising edges), fraction of
   stationary streams with >= 1 alarm, distribution of per-stream open-step rates,
   censored time to first false alarm (Kaplan-Meier, horizon 320 monitored steps).
5. Same-generator null audit: within the 1000 calibration streams of each seed (same
   generator and digit split), 200 random splits (RNG seed 4242) into a calibration part
   of size n in {250, 500} and a disjoint test part of 500 streams; report the mean and
   spread of the resulting open-step rates.
6. False activations of the adaptive systems: fraction of pre-change steps with the
   adapted copy active, base-to-adapted activations and updates before the change.
7. Persistence ablation for detection: k in {1, 3, 5}, each recalibrated.
8. Standard ADWIN with a valid confidence parameter (delta = 0.99, the largest grid value
   <= 1), detection only, reported next to the delta > 1 heuristic.
