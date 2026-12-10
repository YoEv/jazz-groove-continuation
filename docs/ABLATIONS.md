# Ablation study

All models continue a five-second drum/bass input with ten generated seconds.
The website's labels correspond to these code paths:

| Arm | Initialization / parent | Changes | Updates | Reproduction command |
|---|---|---|---:|---|
| `uniform` | Pretrained Large | Uniform continuation CE + 0.1 original-model KL | 3,200 | `python scripts/run_ablation.py uniform --execute` |
| `weighted` | Same pretrained Large | Rhythm-weighted CE + same KL | 3,200 | `python scripts/run_ablation.py weighted --execute` |
| `dual` | Pretrained Large, duplicated codebook input/output banks | Separate drum/bass outputs, per-part rhythm weighting, intermittent loudness loss | 3,200 | `python scripts/run_ablation.py dual --execute` |
| `mixed` | Pretrained Large | Mono mix output, independent part labels combined by maximum, mix loudness loss | 3,200 | `python scripts/run_ablation.py mixed --execute` |
| `continued` | Mixed step 3,200 | Same losses, continuation control | +200 | `python scripts/run_ablation.py continued --execute` |
| `next-onset` | Same mixed step 3,200 | Same losses + 0.1 first-onset time/instrument supervision | +200 | `python scripts/run_ablation.py next-onset --execute` |
| `small-continued` | Pretrained native Small | Same mixed-output losses | 200 | `python scripts/run_ablation.py small-continued --execute` |
| `distilled` | Same pretrained native Small | Same losses + 0.25 KL from frozen `continued` teacher, T=2 | 200 | `python scripts/run_ablation.py distilled --execute` |

These are not eight independent single-factor ablations. Uniform vs weighted,
continued vs next-onset, and Small continued vs distilled are the direct
controls. Dual vs mixed changes the output representation and associated
losses together. Comparing those conditions alone cannot isolate one loss term.

The first four teachers are evaluated at step 3,200. Uniform/weighted retain the
4,000-step LR schedule used in the original full run. The historically selected
step-3,800 SFT checkpoint is not the matched step-3,200 ablation checkpoint.
The final deployment student is KD200, not the earlier reduced-layer KD runs.

## Validation results

One input window and one generated sample per composition, eight compositions,
temperature 1.00. Higher is better except accent distance. These values are
recomputed from `release/results/validation.json`.

| Condition | First 2 s F1 | Full 10 s F1 | Continuity | Bar-grid F1 | Accent distance ↓ |
|---|---:|---:|---:|---:|---:|
| Large, uniform | .749 | .477 | .488 | .461 | .264 |
| Large, rhythm weighted | .622 | .321 | .272 | .356 | .276 |
| Large, separate outputs | .712 | .500 | .389 | .511 | .263 |
| Large, mix with part labels | .733 | .518 | .357 | .453 | .275 |
| Large, same losses +200 | .541 | .439 | .384 | .468 | .256 |
| Large, next onset +200 | .637 | .321 | .282 | .537 | .271 |
| Small, continued 200 | .774 | .483 | .448 | .604 | .259 |
| Small, distilled 200 | .727 | .544 | .419 | .625 | .261 |

Adding next-onset supervision changes input-grid F1 by −.118 (paired bootstrap
95% interval [−.310, .072]) and bar-grid F1 by +.069 ([−.157, .316]).
Distillation changes input-grid F1 by +.060 ([−.127, .280]) and bar-grid F1 by
+.020 ([−.174, .218]). All four intervals include zero. These eight single-draw
examples do not establish a general quality improvement.

The released KD200 model card reports fixed-24 composition-macro codec NLL
2.0113 before training and 1.9864 after training. NLL and generated-audio beat
alignment measure different behavior; their validation selections differ.

## Temperature comparison on additional tunes

Six additional examples appear on the Listening Analysis page; only three are
held out (`val` or `test`). Aggregate held-out scores exclude the other three.
At fixed weights, input, and sampling seed 42:

| Model | Full 10 s F1, T=1.00 | Full 10 s F1, T=0.90 |
|---|---:|---:|
| Large, next onset | .581 | .906 |
| Small, distilled | .500 | .698 |

This is a sampling-temperature comparison. Individual tunes respond differently;
see all eight model rows with `python scripts/summarize_results.py`.
Some test works had earlier pilot exposure, as recorded in
[the historical exposure inventory](../release/results/historical-exposure.json);
“held out” refers to this training split, not a pristine unseen research history.

## Evaluation definition

Beat This! 1.1.0 (`final0`, no DBN) estimates beats. A linear fit to the seed beats
extrapolates the input grid into the continuation. `mir_eval` 0.8.2 supplies beat
F1 and continuity. First-2-second F1 scores [5,7); full F1 scores [5,15).
Bar-grid F1 uses evenly spaced beats inside annotated bars. Accent distance
averages Jensen–Shannon distances between two-beat phase histograms of spectral
flux in three frequency bands (35–180, 180–1500, 1500–10000 Hz).

Half-beat displacement and altered-subdivision synthetic controls are archived
with the original results. Detected beats/onsets are estimates. These measures
do not measure bass pitch, unintended instrument timbres, listening preference,
or performance usability. Follow [the reproduction guide](REPRODUCING.md) to
retrain or rerun the detector; use the [website](https://jazz-groove-continuation-study.evevstudio.chatgpt.site/)
for matched listening.
