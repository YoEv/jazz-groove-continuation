# Reproducing the final experiment

You can verify archived results without a GPU, generate with released KD200,
or retrain the eight conditions. Normal inference downloads only KD200.
Retraining creates intermediate weights locally.

## 1. Environment and existing results

Run commands from the repository root with Python 3.11/3.12. Install a suitable
PyTorch build first, then `requirements.txt`. CUDA is required by the trainers.
Historical training used BF16 and Transformers 4.57.6; Apple inference was tested
with PyTorch 2.11. New hardware/software can change numerical results.

```bash
python -m pip install -r requirements.txt
python scripts/verify_release.py
python scripts/summarize_results.py
```

The table summarizer uses Python's standard library; verification uses NumPy
and SoundFile. For inference, follow the main README.

## 2. Rebuild the single source corpus

```bash
python scripts/prepare_data.py
```

This selectively downloads the JazzSAMBA catalog, drums/bass, MIDI, charts, and
official split lists from Zenodo. It then runs manifest creation, split audits,
and labeling. Source archive names/sizes are pinned in
`training/fetch_full_corpus.py`. Plan for substantial network/disk use.

The output `artifacts/full-corpus-stride1/` contains train/validation/test
manifests, labeled manifests, NPZ labels, source hashes, and audits. Complete
data is required; the local three-tune pilot is insufficient. Manifest creation
refuses an existing output directory: retain or move an earlier build before
starting afresh. Downloads reuse CRC-verified existing source members.

The audit rejects cross-partition identical audio, missing windows, duplicate
IDs, and alternate takes crossing partitions. See the
[label audit](../LABEL_METHOD_AUDIT.md) for expectancy, attribution,
metrical/microtiming labels, and transcription limitations.

The eight packaged five-second seeds exercise inference. They do not replace
the complete validation recordings. `release/validation/fixed24.json` pins the
24 validation window IDs used for NLL without referring to private paths.

## 3. Cache official initialization weights

The final trainers use `local_files_only=True`. Download pinned upstream models:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("facebook/musicgen-large", revision="15ccdc92099879e47b6da12c350cdb71d4eab3ca")'
python -c 'from huggingface_hub import snapshot_download; snapshot_download("facebook/musicgen-small", revision="4c8334b02c6ec4e8664a91979669a501ec497792")'
```

These are upstream initializations, not other project checkpoints.

## 4. Train the teachers

Preview commands with `python scripts/run_ablation.py ARM`. Add `--execute` to
run on the current CUDA machine. No rental infrastructure is required. Run serially:

```bash
python scripts/run_ablation.py uniform --execute
python scripts/run_ablation.py weighted --execute
python scripts/run_ablation.py dual --execute
python scripts/run_ablation.py mixed --execute
python scripts/run_ablation.py continued --execute
python scripts/run_ablation.py next-onset --execute
```

Outputs go to `outputs/reproduction/ARM/`. Uniform/weighted run 3,200 steps of a
4,000-step schedule using `--stop-after-step 3200`. Do not replace this with
`--steps 3200`, which changes the learning-rate schedule. The portable command
uses microbatch 1 and accumulation 16: both conditions draw the same effective
batch of 16 windows. Historical training used measured batch settings; different
microbatch/dropout execution can change numerical results.

Dual and mixed each train for 3,200 steps. Both continuation arms start from
**the same mixed checkpoint**, restore its sampler state, and train another
200 steps. Next-onset adds event supervision at weight 0.1; continued uses 0.

The final trainer scores the fixed 24 validation windows and renders all eight
listening windows. It records settings, training draws, validation results,
checkpoint, and WAVs. Its `--microbatch` can be reduced to 1 for lower memory;
record such changes. Resume using the printed command plus `--resume`.
For the full trainer, use `--resume PATH/step-NNNN.pt` with original arguments
and frozen sources; guards reject incompatible changes.

## 5. Train matched Small arms

```bash
python scripts/run_ablation.py small-continued --execute
python scripts/run_ablation.py distilled --execute
```

Both start from native pretrained Small, train 200 steps at batch 8 with the
same data order, and share rhythm weighting, pretrained-model KL, and mix
loudness loss. Distilled alone adds teacher KL, coefficient 0.25, temperature 2
with temperature-squared scaling. Its teacher is `continued/checkpoint.pt`,
**not next-onset**. The wrapper computes and passes the reproduced teacher's
SHA-256; legacy commands retain the historical digest by default.

Check the matched data draws before exporting:

```bash
python - <<'PY'
import json
from pathlib import Path
root = Path('outputs/reproduction')
def draws(arm):
    return [json.loads(line)['windows'] for line in (root/arm/'training.jsonl').read_text().splitlines()]
a, b = draws('small-continued'), draws('distilled')
assert len(a) == len(b) == 200 and a == b
PY
```

## 6. Export the reproduced student

The exporter expects `distillation/` and a paired-run receipt. Stage the completed
run after the check above, using the actual teacher hash:

```bash
python - <<'PY'
import json, shutil
from pathlib import Path
source = Path('outputs/reproduction/distilled')
pilot = Path('outputs/reproduced-small-pilot')
pilot.mkdir(exist_ok=False)
shutil.copytree(source, pilot/'distillation')
spec = json.loads((source/'specification.json').read_text())
(pilot/'comparison.json').write_text(json.dumps({'paired_windows': True, 'teacher_sha256': spec['kd_teacher_sha256']}))
PY
python ops/export_small_distillation_hub.py outputs/reproduced-small-pilot outputs/kd200-export
```

The exporter checks step count/configuration/teacher lineage and exact tensor
equality after saving/reloading the merged FP16 model. Its adapter and provenance
belong to the same selected run. Serving needs only the merged weights and
processor/configuration files. No upload is needed to use your reproduced model.

## 7. Render and evaluate

The final trainer renders the dual/mixed/continued/next-onset/Small arms itself.
For reproduced uniform and weighted checkpoints:

```bash
python scripts/render_teacher.py outputs/reproduction/uniform/step-3200.pt outputs/uniform-audio
python scripts/render_teacher.py outputs/reproduction/weighted/step-3200.pt outputs/weighted-audio
```

The new renderer uses recorded per-window seeds. Historical uniform/weighted
rendering used batched RNG draws, so these are fresh samples. For a new paired
comparison, fix seeds, window IDs, dtype, and batching in advance across all
conditions. Do not attribute a new-sample difference solely to training.

To recompute published validation metrics from historical audio:

```bash
python -m pip install -r requirements-evaluation.txt
python scripts/evaluate_validation_audio.py --download
```

This downloads 64 mix clips (~115 MB), verifies SHA-256, runs Beat This! `final0`
without DBN, and computes join F1, full 10-second F1, continuity, bar-grid F1,
and accent distance. The input grid uses only the five-second seed. Annotated
grid positions are evaluation labels from the archived chart metadata. Beat
This! may download its own checkpoint on first use.

The source filenames and hashes are in `release/results/audio-sources.json`.
To score newly trained conditions, use the same evaluator functions in
`ops/evaluate_groove_pilot.py` on your rendered WAVs with the same fixed IDs;
the historical-download command intentionally rejects modified audio.
`python scripts/summarize_results.py` separately recomputes aggregate tables
from saved per-clip scores. For Listening Analysis it selects only the three
`val`/`test` tunes; the other three are training demonstrations.

## Verification scope

The compact audio package, table aggregation, command construction, Python
compilation, and relevant CPU tests were checked in this refresh. CUDA
retraining, export, model inference, and Beat This! rescoring were not rerun.
Historical outputs supply the reported experimental measurements. Beluga could
not be reached by hostname; the portable recipes avoid its filesystem and
rental orchestration. Full retraining is a documented recipe, not a claim of a
freshly completed reproduction on this Mac.
