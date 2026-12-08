# Pre-registration of the confirmatory run

Written before any confirmatory seed (0-4) or any test-split stream was evaluated.
Everything below was fixed on the development seed (99) and development streams drawn
from the calibration digit split (MNIST train images 50000-59999). Thresholds for H1-H5
are copied from the proposal (Section 3) and are not changed after seeing results.
All hypotheses are reported whether or not they hold.

## Design (locked in `config.json`)
- Data: regime-switching Moving MNIST, 2 digits, 64x64, bilinear sub-pixel rendering,
  elastic bounces, speeds clipped to [1, 7] px/step in every regime. Regime B adds a
  constant acceleration of magnitude g in a random direction per stream.
- Streams: 363 frames -> 360 prediction steps. Steps [0,120) regime A, [120,240) regime B,
  [240,360) regime A again (return). Steps [0,40) are the reference window (no monitoring).
- Primary shift magnitude g = 2.0 px/step^2; secondary magnitudes (detection only) g = 1.0, 3.0.
- Test digits: MNIST test split. Calibration digits: MNIST train 50000-59999.
  JEPA training digits: MNIST train 0-49999.
- Per condition: 200 independent test streams; 1000 calibration streams; 5 training seeds.
- alpha in {0.01, 0.05}; every result is reported separately for each alpha.
- Hyper-parameters: see `config.json` (k, W, lr, burst, cooldown, k_revert, R, CUSUM kappa,
  ADWIN grid). CUSUM's reference value kappa was tuned on dev streams to minimise CUSUM's
  own detection delay (in CUSUM's favour). The adaptation learning rate was tuned on dev
  streams to minimise the post-change error of always-adapt (in always-adapt's favour).

## Unit of analysis
Each test stream is evaluated under all 5 seeds; per-stream quantities are averaged over
seeds, giving n = 200 paired observations per method. Bootstrap CIs (10,000 resamples of
streams, percentile). One-sided Wilcoxon signed-rank tests on paired per-stream values.
Holm correction across the 5 hypotheses, separately for each alpha. A hypothesis is
"supported" if its point estimate meets the threshold AND its Holm-adjusted p < 0.05;
"threshold met, not significant" and "not met" are reported as such.

## Hypotheses and metrics
- H1 (false alarms): on 200 stationary (A-only) streams, the fraction of monitored steps
  at which the conformal gate (k=3) is open, averaged over streams and seeds, lies in
  [0.5 alpha, 1.5 alpha]. Test: two one-sided bootstrap tests (TOST); p = max of the two.
- H2 (detection): on the A->B->A streams at g = 2, median (over streams) of the
  seed-averaged detection delay of the conformal gate <= 0.7 x that of CUSUM, both
  calibrated to the same alpha. Delay = first alarm step at or after the change minus the
  change step; streams without an alarm in B are censored at 120 and counted as misses
  (miss rate reported). Test: Wilcoxon on d = delay_conf - 0.7 delay_cusum < 0.
- H3 (recovery): R = (E_B(frozen) - E_B(gate+memory)) / (E_B(frozen) - E_B(always)) >= 0.7,
  where E_B is the mean latent prediction error over steps [120,240), measured before any
  update that uses the target frame. Test: Wilcoxon on (F-G) - 0.7 (F-A) > 0.
- H4 (forgetting): with E_A2 the mean error over the return segment [240,360),
  E_A2(gate+memory)/E_A2(frozen) - 1 <= 0.05 AND E_A2(always)/E_A2(frozen) - 1 >= 0.15.
  Test: intersection-union, p = max of Wilcoxon(G - 1.05 F < 0) and Wilcoxon(A - 1.15 F > 0).
- H5 (compute): mean number of gradient steps of gate+memory <= 0.25 x always-adapt
  (one gradient step on the same window size counts as one update for both).
  Test: Wilcoxon on U_gate - 0.25 U_always < 0.

## Secondary (descriptive, no hypothesis test)
k=1 conformal gate, ADWIN detector, event rates, detection at g = 1 and 3, CUSUM and
ADWIN gated systems, gate without memory, fraction of time adapted per segment.

## Development decisions (made on dev seed 99 / dev streams only, before locking)
1. Global-vector JEPA (256-d) had relative prediction error ~0.35 and the shift barely
   changed its surprise -> replaced by a spatial JEPA (8x16x16 latent, conv predictor),
   relative error ~0.13.
2. Base-regime surprise level differs ~8x between streams (digit identity), swamping the
   shift. All detectors (conformal, CUSUM, ADWIN) therefore receive the same
   self-referenced surprise x_t = log s_t - median(log s_0..s_{R-1}), R = 40.
3. Adapting only the 1x1 head recovered ~3% of the post-change error; the adapted part is
   therefore the last 3x3 conv + 1x1 head of the predictor ("tail"), optimised with Adam.
4. Always-adapt lr chosen from {3e-4, 1e-3, 3e-3} by lowest regime-B error: 1e-3.
5. CUSUM kappa chosen from {0.25, 0.5, 1.0, 1.5, 2.0, 3.0} by CUSUM's own median delay: 1.0.
6. ADWIN cannot reach alpha with delta <= 1 (event rate ~2e-4); its delta grid is extended
   to 18 (beyond its theoretical range; ln(2n/delta) stays positive for n >= 10).
7. Revert rule: base calm (x <= q1) for k_r consecutive steps AND base mean surprise <=
   adapted mean surprise on those steps (the first version reverted wrongly inside B).
8. Gate budget: burst 10 Adam steps, cooldown 24, k_r = 8, k = 3, W = 32
   (dev candidates: burst/cooldown 20/32, 10/24, 10/40 with lr 3e-3).
Locked config: config.json. Confirmatory seeds 0-4, test streams from the MNIST test split.
