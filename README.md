# Jazz Groove Continuation

**Five seconds of drums and bass in, ten seconds of new accompaniment out.**
This repository contains the completed MusicGen teacher/student experiment,
its ablation recipes, evaluation artifacts, and the local WAV service for a
Max for Live interface. The selected deployment model is **KD200**, a native
MusicGen Small student trained with guidance from an adapted Large teacher.

| Start here | Link |
|---|---|
| Compare all eight conditions and their beat scores | [Experiment website](https://jazz-groove-continuation-study.evevstudio.chatgpt.site/) |
| Compare temperatures 1.00 and 0.90 on additional tunes | [Generalization examples](https://jazz-groove-continuation-study.evevstudio.chatgpt.site/generalization/) |
| Download the selected weights | [KD200 on Hugging Face](https://huggingface.co/Dev4IC/jazz-groove-small-kd200) |
| Rebuild data, train, distill, export, and evaluate | [Reproduction guide](docs/REPRODUCING.md) |
| Website contents and interpretation | [Website guide](docs/WEBSITE.md) |
| Controls and measured results | [Ablation study](docs/ABLATIONS.md) |
| Model dimensions, losses, and data boundaries | [Architecture](docs/ARCHITECTURE.md) |
| HTTP and Max for Live integration | [Student interface](STUDENT_INTERFACE.md) |

## Architecture

![Training and inference architecture](docs/figures/architecture.svg)

The final student uses MusicGen Small's original 24-layer decoder, frozen T5
text conditioning, and frozen 32 kHz EnCodec. Rank-8 LoRA adapters learn from
recorded continuation tokens and the Large teacher's token distributions.
At deployment, LoRA is merged and the Large teacher is unnecessary. The output
is mono audio; the separate-stem teacher is an ablation condition.

The distillation teacher is the **mixed-output teacher continued for 200 steps
with the same losses**. The next-onset teacher is a separate experimental arm.

## Download and generate

Use Python 3.11 or 3.12. Install the PyTorch build for your device first; the
tested Apple MPS path uses PyTorch 2.11. Transformers is pinned to 4.57.6.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch>=2.11'
python -m pip install -r requirements.txt
python scripts/download_model.py
python serve_student.py --model checkpoints/kd200 --device cuda --temperature 1.0
```

For Apple Silicon:

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.40 \
python serve_student.py --model checkpoints/kd200 --device mps --temperature 0.9
```

Use `--device cpu` for CPU inference. The server binds to `127.0.0.1:8765`.
It accepts an exactly five-second WAV and returns only the ten-second continuation:

```bash
curl --fail-with-body http://127.0.0.1:8765/health
curl --fail-with-body --max-time 120 -H 'Content-Type: audio/wav' \
  --data-binary @release/validation/08-blue_skies-preferred-000092--seed.wav \
  'http://127.0.0.1:8765/generate?seed=42' --output continuation.wav
```

The downloader pins revision `3a706457348d21e1ba11adf2b8143f63d2162eb0` and
downloads one standalone FP16 model with its processor/configuration files.
Merged weights: 1,178,059,340 bytes. Decoder: 419,584,000 parameters.
Earlier project checkpoints are unnecessary. Launching the service without
`--model` also defaults to this pinned KD200 release.

## Data and music included here

The only source corpus for the final experiment is
[JazzSAMBA](https://zenodo.org/records/22943963), by Phillip Long and contributors.
Its official composition split is frozen before extracting overlapping windows:

| Partition | Compositions | 15-second windows, one-second stride |
|---|---:|---:|
| Train | 60 | 45,915 |
| Validation | 8 | 5,991 |
| Test | 8 | 4,881 |

Alternate takes stay together. Adjacent windows overlap by 14 seconds. Training
conditions on the first five seconds and applies token losses to the final ten.
Charts and MIDI supervise losses; future labels do not enter model conditioning.

The compact release retains **one validation input set**: eight five-second
recorded mixes, one per validation composition. The 24 fixed validation IDs
used for codec NLL are also included as metadata. These are two selections
within the same validation partition. Full recordings, training data, codec
caches, and intermediate weights are downloaded or rebuilt when needed.

- [Validation inputs and selections](release/validation/)
- [Generated music](release/generation/): eight validation KD200 clips and twelve
  additional KD200 clips, six tunes at two temperatures. Each includes the
  five-second recorded opening followed by ten generated seconds.
- [Audio manifest](release/manifest.json): SHA-256, title, source split,
  temperature, and source URL. The additional tunes include three training
  demonstrations and three held-out examples.
- [Per-clip scores](release/results/): all eight model conditions. Other ablation
  audio remains on the website and can be downloaded for detector rescoring.

```bash
python scripts/verify_release.py
python scripts/summarize_results.py
```

## Results and limits

At temperature 1.00, KD200's full-continuation beat F1 averages **0.544** across
eight validation clips, versus **0.483** for matched Small continued training.
The paired bootstrap interval for this difference includes zero. KD200 is the
selected deployment model; it does not lead every metric or tune.

On the same three additional held-out tunes, changing temperature from 1.00 to
0.90 raises KD200's mean full-continuation F1 from **0.500 to 0.698**, and the
next-onset teacher's from **0.581 to 0.906**. Individual tunes respond differently.
Beat This! estimates beats; these scores do not establish musical quality,
bass correctness, timbre, or usefulness in live performance.

The study audio uses the historical BF16 adapter path. The standalone release
merges LoRA in FP16, so fresh outputs can differ. Seeds, temperature, dtype,
batching, and hardware matter when comparing generations.

## Repository map

```text
scripts/                  portable download, reproduction, scoring, verification
training/                 data readers, labels, LoRA, codec sampling, losses
ops/train_musicgen_dual_stem_teacher.py  final stem/mix/student trainer
train_musicgen_full.py    uniform/rhythm-weighted Large trainer
serve_student.py         KD200 local HTTP service
release/                 validation inputs, generated music, measured scores
docs/                    architecture, ablations, reproduction, historical README
sites/public-groove-study/dist/  local website snapshot, when present
```

Earlier RL, observer, and reduced-layer student investigations remain in the
research history. They are not required to reproduce KD200. The
[previous README](docs/HISTORICAL_README.md) records earlier progress; its
relative links refer to the original repository root.

## Attribution and terms

MusicGen weights and the selected derived checkpoint use
[CC BY-NC 4.0](https://huggingface.co/Dev4IC/jazz-groove-small-kd200).
Keep the [JazzSAMBA notice](release/JazzSAMBA-NOTICE.txt) with redistributed
recordings. Derived MIDI and debleeded audio are estimates. This repository
does not replace upstream model or dataset terms.
