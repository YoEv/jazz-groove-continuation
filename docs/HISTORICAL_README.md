# Jazz Groove Continuation

The experiment uses **MusicGen Large only**. A five-second drum/bass seed
conditions a ten-second continuation for piano improvisation. YuE2 was
removed by user instruction.

The first pilot distills the SFT3800 teacher into a six-layer MusicGen
decoder. The student shares the frozen text encoder and audio codec.
The 128-step pilot uses real continuation cross-entropy and full-vocabulary
teacher KL (temperature 2, equal weights after temperature scaling).
On 24 fixed validation windows across eight works, student codec NLL
falls from 9.020 to 4.382, with the teacher at 1.901 in the same run.
The student is an early listening candidate. [Student model and interface setup](STUDENT_INTERFACE.md). See the
[pilot result](artifacts/review-metadata/musicgen-student-kd-002/result.json)
and [training settings](ops/musicgen-student-kd-002-specification.json).

A second run continues from that BF16 checkpoint for 640 optimizer steps
using 1,280 new windows balanced across all 60 training compositions.
The fixed validation NLL improves from 4.382 to 4.042. The selected checkpoint
is step 640 and its warm 4090 generation plus audio decode takes 6.53–6.59
seconds per ten-second continuation. The 436,293,632-parameter decoder
file is 872,622,491 bytes. Text conditioning and the audio codec are separate.
See the [continuation result](artifacts/review-metadata/musicgen-student-kd-003/result.json)
and [settings](ops/musicgen-student-kd-003-specification.json).

All complete fifteen-second windows are enumerated at exactly one-second
stride across the76 compositions and both takes. Composition splits are
frozen before windowing:60 train,8 validation,8 test. There are45,915 training,
5,991 validation and4,881 test windows. Adjacent windows share audio and are
correlated. Chart beat/tempo information supervises labels; future charts
and target events do not enter the policy's seed/caption context.

The label-weighted **4,000-update SFT run is complete**. Its fixed BF16
validation codec NLL improves from2.26618 to1.90103; the candidate chosen before
test scoring is checkpoint3800(1.89944). Expanded paired evaluation covers739
windows from16 heldout compositions; both candidates beat original on every
composition mean. At update2870,all45,915 training windows had been used in
the retained trajectory. Four unsaved updates were rolled back/replayed after
a financial stop; this is not a claim that physical execution never repeated.
Test works14 and33 had earlier pilot exposure and are reported separately.
[Full settings](configs/full_training.yaml),[label methods and paper adaptations](LABEL_METHOD_AUDIT.md).

The [actual event-policy trial](MUSICGEN_EVENT_RL_TRIAL.md) has independently
verified **two real Large RL updates**,with exact LoRA/Adam continuation.
Matched FP32 fixed-validation macro NLL is1.811792(SFT3800),1.811602(RL1),
1.811613(RL2). Both beat SFT3800 on all eight composition means,but RL2
regresses slightly against RL1 on four;neither RL candidate is adopted.
These FP32/eager values are not compared directly to the earlier BF16 values.
Both independent audits verify the complete trajectories and768 Adam states.
All12 fixed original/SFT3800/RL2 audio comparisons are archived on Beluga;
a [minimal offline listening page](artifacts/musicgen-event-rl-preview-002/index.html)
preserves one unselected representative set. All four local clips enter browser
playback;human listening remains pending. Owned compute is stopped,disk retained.

A separate [captured drum-velocity head](DRUM_VELOCITY_HEAD.md) completes4000 CPU
updates,without MusicGen updates or reward adoption. On five validation works,
detected time/class/velocity joint F1 improves .34025→.63148 against a fit-only
class prior. Dense and sparse independent matching algorithms agree exactly.
Recording-gain stress on eight calibration excerpts still causes substantial
velocity drift;the head is not a reliable generated-audio reward. Raw-waveform
future-zero/truncation checks preserve available past predictions exactly.

The [new gain-invariant velocity trials](DRUM_VELOCITY_ROBUSTNESS.md) each complete
another4000 CPU updates. A295153-parameter model trained on213990 reference
notes plus94058 uniquely matched detector-frame views improves detected
velocity NLL3.68519→3.42809 on every validation composition and macro joint
F1 .63148→.66053. One work's F1 decreases;not all metrics improve. Fixed-event
velocity medians stay identical under gains0.5/1/2,but the onset detector still
changes candidates with gain. These are observer updates,not additional Large
RL updates;generated-audio calibration and complete event rewards remain open.

This is an **estimated-onset/instrument component diagnostic**,not a complete
musical reward or a listening-quality result. Bass pitch,release,velocity,
lightweight inference and actual Live performance remain incomplete. The
original model remains active under [active_model.yaml](configs/active_model.yaml);
experimental adapters never replace it automatically.

[Aligned drum/bass WAV packages](ABLETON_AUDIO_HANDOFF.md) are available for
manual Live import. Their examples use earlier original-policy continuations,
not the new RL candidate. Raw five-second seeds and ten-second stem alignment
are independently checked;Live UI/control and piano-performance testing are
pending. Earlier [SFT listening report](artifacts/checkpoint-preview-4000.html)
contains original/selected3800/final4000 previews;playback review is incomplete.

The [proper event-distribution objective](EVENT_DISTRIBUTION_OBJECTIVE.md)
compares independent same-context policy draws to expert event samples with
a separate codec-policy KL. Pair interactions require a distinct unbiased
baseline. Exact-gradient tests and sequential full-history update tests pass;
caches are not detached and the ten-second horizon is not truncated.
[RL contract](EVENT_RL_CONTRACT.md),[current evidence and historical runs](EXPERIMENT_STATUS.md).

Prior diagnostics remain available as research evidence:

- [Common observations and two fitted onset judges](COMMON_ONSET_JUDGE_PILOT.md):
  all45,915 training windows and64 original-policy references use one frozen
  observation map. Conditional NLL improves,but the ratio reward fails bass
  removal and is not adopted.
- [Reference-policy sampling and objective audit](EVENT_REFERENCE_PILOT.md):
  a fitted background is not automatically the reference-policy event law.
- [Bass coverage and mixed observer](BASS_MIX_OBSERVER.md),[full-take drum observer](DRUM_OBSERVATION_PILOT.md)
  and[velocity supervision limits](VELOCITY_SUPERVISION_AUDIT.md):MIDI completeness,
  transcription accuracy and unknown musical fields are checked separately.
- [Joint-event prototypes](JOINT_EVENT_JUDGE.md) and earlier judge/reward trials
  retain their failed controls;their optimizer updates are not MusicGen RL.

```sh
# Local causal labeling and policy-gradient checks (requires numpy, PyYAML and torch)
python3 -m unittest discover -s tests -v
# Inspect/download selected official source members; never downloads full ZIP implicitly
python3 fetch_pilot_data.py --list --pattern 'async/splits/*'
# After the three selected validation takes and small derived archive are present
python3 prepare_pilot.py
python3 evaluate_loop.py artifacts/pilot/windows.jsonl --output artifacts/pilot/loop_metrics.json
# Actual CUDA pilot backend: Transformers
python3 pilot_musicgen_hf.py artifacts/pilot/manifest.jsonl --output outputs/musicgen-hf-pilot-001
```

`causal_events.py` supplies a causal heuristic timing prior and the PPO clipped
policy-loss primitive. It is not a complete RL trainer or a calibrated evaluator
of note attributes. YuE2's executed MIDI-to-ABC conditioning generates semantic
tokens and audio successfully, but uses different inputs from MusicGen's raw
audio continuation; report those conditions separately.

Train a model on 15-second jazz rhythm-section excerpts. A musician writes a five-second drum-and-bass opening in Ableton. A lightweight model generates ten more seconds of drums and bass for the musician to improvise piano over.

## Dataset

| Corpus | Scale | Scores and tracks | Use |
| --- | --- | --- | --- |
| [JazzSAMBA](https://doi.org/10.5281/zenodo.22943963) | 76 standards, multiple takes | Recorded drum and bass stems, timed bar/chord charts, MIDI. Captured drum MIDI on asynchronous sessions. Bass MIDI comes from automatic transcription. | Primary corpus |
| [Jazz Trio Database](https://www.repository.cam.ac.uk/items/cf8f6655-2f15-49e7-a08b-ba258d3c63b1) | 44.5 hours | Bass and drum onset annotations, piano MIDI, and [request-access separated audio](https://zenodo.org/records/13828030) | Larger source for onset-only experiments |
| [FiloBass](https://doi.org/10.5281/zenodo.10069709) | 48 tracks | MusicXML bass scores, aligned MIDI and bass audio | Reference for bass transcription checks |

JazzSAMBA is the best fit among the sources checked for paired rhythm-section tracks and chart annotations. Its charts describe harmony and form. They do not provide a complete hand-engraved drum-and-bass score. Review the corpus terms before acquiring recordings or using them for training.

## Pipeline

1. Read the corpus catalog and choose aligned drum and bass takes with usable beat grids. Keep independent file references for the stems, transcriptions and score or chart. Exclude other instruments. Split by composition before windowing so alternate takes of a standard stay together.
2. Extract every complete 15-second window at starts 0,1,2,... seconds, without a per-song limit. Use the first five seconds as conditioning and the final ten as observed continuation. Window starts need not be downbeats; retain the original event timing and chart beat positions. Carry over event provenance, pitch or drum note, duration and velocity where available. Clip note tails at the window end during export and preserve carry-in notes separately if needed for audio rendering.
3. Run the labeler on normalized excerpts. It produces a metrical division for each event, a continuous expectancy score per future time bin and contribution weights for the seed intervals that support each score. Keep measured events and derived labels distinct.
4. Compare two experiments on the same split. Adapt MusicGen Large on the continuation task for the fine-tuning arm. Use the validated MusicGen as a teacher and train a compact student for the knowledge-distillation arm. Use a shared drum-and-bass representation for student supervision. Confirm the teacher's conditioning interface and output alignment in a pilot before choosing audio tokens, transcribed note events, or compatible logits for distillation. Fine-tuning changes the model's behavior. The lightweight deployment target is the student.
5. Compare against looping the seed. On held-out songs measure onset agreement and tempo/pulse continuity, then listen for playable drum/bass interaction. Record time to generate ten seconds and test piano improvisation over the result in Ableton.

Corpus extraction, pilot generation, continuation-only MusicGen LoRA training
and rental supervision are implemented. Calibrated event RL,
student distillation and the Ableton device remain implementation stages. Both `configs/experiment.yaml` and `configs/pilot.yaml` now target MusicGen.
YuE2 has been discontinued by user instruction; historical pilot results remain
in the status record. See `TRAINING_RESEARCH.md` for source-backed training fixes.

## Current labels and training

The cached official configuration was inspected at the pinned revision;
`architecture_audit.json` records its SHA256 alongside the corpus artifacts.

| Component | Actual architecture / update policy |
| --- | --- |
| MusicGen decoder | 48 layers, width 2,048, 32 attention heads, FFN width 8,192; original weights frozen |
| Text encoder | T5, 12 layers, width 768, 12 heads; frozen |
| Audio codec | EnCodec, 32 kHz mono, four codebooks of size 2,048 at 50 Hz; frozen |
| Decoder adapters | Rank 8, alpha 16, dropout .05; q/v/out projections in self/cross attention plus both FFN linears; 17,301,504 trainable parameters |
| Audio context / targets | Four × 250 independently encoded seed frames; loss only on four × 500 continuation frames, with MusicGen's delayed codebooks |

The actual training path keeps conditioning and supervision separate:

```mermaid
flowchart LR
    A["Composition split first<br/>15 s windows, stride 1 s"] --> S["Isolated first 5 s<br/>independent resampling + EnCodec"]
    A --> T["Recorded next 10 s<br/>continuation codec targets"]
    A --> E["MIDI + chart supervision<br/>provenance retained"]
    S --> P["Frozen MusicGen Large<br/>trainable decoder LoRA"]
    S --> R["Frozen original reference<br/>LoRA disabled"]
    T --> C["Continuation-only<br/>label-weighted cross entropy"]
    P --> C
    E --> L["Desain attribution + chart division<br/>seed CWT + online PIPPET"]
    L --> C
    P --> K["Token-distribution KL"]
    R --> K
    C --> U["Update LoRA only<br/>CE + 0.1 KL"]
    K --> U
```

The actual caption is genre-level text encoded by frozen T5; it is shared by
policy and reference, with ten-percent null conditioning during training.
The recorded target and chart labels supply losses, not future conditioning.
Online PIPPET predictions use only events before their prediction bin; chart
positions may describe the target because they are supervision. Codec tokens
are audio representation decisions, not musical-event labels. LoRA reduces
trainable parameters; this run still needs the Large backbone at inference
and is not the lightweight distilled student.

- **Attribution:** Desain's implicit-interval decomposition, applied to all pairs among recent onset groups. Integer/divisor ratio peaks, explicit kernel parameters and the recent-history cap are documented adaptations. Top interval contributions plus residual mass sum to one; these are not neural attention or listener ratings.
- **Division, tempo and microtiming:** annotated bar positions interpreted with the catalog meter; original onset times and signed grid offsets are retained. These reference-chart values are supervision, never future information supplied to the model.
- **Rhythmic structure:** an isolated five-second seed CWT uses Smith and Honing's Morlet/ridge framework. No continuation onset enters this analysis.
- **Dynamic expectancy:** Cannon's PIPPET phase/uncertainty filter updates on observed onset groups and on silence. Each 20 ms prediction is recorded before observing that bin. Template fitting uses the seed only; all task-specific choices are documented. This timing model does not judge bass pitch or complete musical quality.

The new implementation is `literature_labels.py` plus
`training/label_full_corpus.py`. `label_data.py` retains the earlier seed-only
baseline and the chart-division helper; it is not the active dynamic labeler.
Bass MIDI and synchronous drum MIDI are automatic transcriptions. Missing
annotations are explicit and mask rhythm weighting without removing audio.

On the configured CUDA machine, after all CRC-verified source members exist:

```sh
python3 training/full_corpus.py
python3 training/audit_split_integrity.py
python3 training/audit_source_events.py
python3 training/label_full_corpus.py --workers 4
# Separate read-only diagnostic; changes neither labels nor training settings
python3 training/audit_expectancy_predictions.py --partition validation
python3 train_musicgen_full.py --steps 4000 --reference-kl 0.1
```

The supervised remote queue `ops/full_corpus_queue.py` sequences corpus
preparation, split checks, labeling and training. Source-event and forecast
diagnostics run separately as read-only jobs. Inspect existing job records before launching
anything; `ops/run_job.py` refuses duplicate task IDs. Decoder batch settings
are bound to successful GPU precheck reports. Checkpoints contain adapter,
optimizer, sampler and RNG state; `--resume` requires the same frozen source,
configuration and input hashes. The original, final step 4000 and selected best
are compared after checkpoint selection is frozen. No adapter is activated
without paired listening review.
The current run has an explicitly recorded evaluation-only source revision:
`source_revisions/evaluation-002` preserves the old evaluator, full diff and
hash-pinned replacement/dependency. Training, labeling and configuration files
remain unchanged. Before any explicit recovery, rerun the read-only
`ops/register_evaluation_revision.py` check with the recorded hashes; this
never restarts a job. Source compatibility is separate from an actual resume
test. See the status record for the completed revision audit.

The source-event audit independently verified 454 MIDI/chart file hashes across
152 takes. The full manifest has 45,915 / 5,991 / 4,881 train / validation / test
windows. Two training takes lack bass MIDI, affecting 980 windows; these audio
windows remain in training with rhythm weighting masked. Across streams with
complete annotation, 8 training and 6 validation windows contain no annotated
onsets. This does not prove silent audio, and the audit removes no windows.
An independent split-integrity audit checks all window IDs, sample offsets,
complete one-second grids and source-audio hashes across partitions. Training
requires its successful report and unchanged manifest hashes.

## Original proposal milestones (historical)



| Days | Milestone |
| --- | --- |
| 1–2 | Confirm corpus terms and usable takes. Map stem, chart and MIDI paths, group by song, export aligned 15-second windows. |
| 3 | Generate the three labels. Inspect swing subdivisions, timing offsets and attribution on several windows. |
| 4 | Test YuE2 on seed/continuation pairs and verify the representation and teacher compatibility. |
| 5–6 | Run fine-tuning and KD pilots, then compare held-out results with the seed-loop baseline. |
| 7–8 | Connect student inference to Ableton and test piano improvisation. |
| 9 | Complete evaluation, demo and shared writing. |


The complete original source archive is now verified on Beluga:910 audio/MIDI/chart
files,5,816,804,329bytes, plus catalog and six official split lists. The independent
[bass-observation pilot](BASS_OBSERVATION_AUDIT.md) used manually verified FiloBass
references with primary held-out works excluded. Validation frame-pitch F1=.65256;
this observer is not adopted for event RL. `requirements-observation.txt` records
its CPU dependencies separately from the pinned MusicGen GPU environment.


The frozen CREPE Full comparison improves the same reference-validation frame-pitch
F1 to.74032 (all9 tracks improve;6 calibration tracks decline), while preserving
exact GPU future-prefix invariance. It is not a complete event extractor.
`training/joint_event_reward.py` now implements normalized joint-bin log-ratio
scoring and a seed-only marginal control. Their fitted parameters, event tests
and adoption gates remain unfinished; actualRL updates remain0.
