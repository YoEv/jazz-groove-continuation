# Jazz Groove Continuation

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
2. Extract downbeat-start 15-second windows. Use the first five seconds as conditioning and the final ten as observed continuation. Retain original event timing and beat alignment. Carry over event provenance, pitch or drum note, duration and velocity where available. Clip note tails at the window end during export and preserve carry-in notes separately if needed for audio rendering.
3. Run the labeler on normalized excerpts. It produces a metrical division for each event, a continuous expectancy score per future time bin and contribution weights for the seed intervals that support each score. Keep measured events and derived labels distinct.
4. Compare two experiments on the same split. Adapt YuE2 on the continuation task for the fine-tuning arm. Use YuE2 as a teacher and train a compact student for the knowledge-distillation arm. Use a shared drum-and-bass representation for student supervision. Confirm the teacher's conditioning interface and output alignment in a pilot before choosing audio tokens, transcribed note events, or compatible logits for distillation. Fine-tuning changes the model's behavior. The lightweight deployment target is the student.
5. Compare against looping the seed. On held-out songs measure onset agreement and tempo/pulse continuity, then listen for playable drum/bass interaction. Record time to generate ten seconds and test piano improvisation over the result in Ableton.

The labeler and YAML configurations are included. Corpus-specific extraction, the YuE2 training adapters and the Ableton device are implementation stages.

## Label definitions

- **Attribution.** Project each recent seed inter-onset interval forward from its right-hand onset. Sum its Gaussian contributions at each candidate time, then normalize across interval terms. The weights describe the contribution to this timing model. They are inspired by [Desain's decomposable expectancy curves](https://doi.org/10.2307/40285564), not listener ratings or neural-model attention.
- **Division.** Map events to the nearest beat-grid positions for quarter-beat divisions, including straight eighths, triplets and sixteenths. Retain signed offset and label events beyond tolerance as off-grid. Observed continuation beat annotations are supervision only.
- **Dynamic expectancy.** Sum the interval projections using seed onsets only and normalize by the strongest candidate. Assign confirmation, omission, surprise or neutral at candidate bins by comparing the score with observed continuation onsets. These scores are proxies for expectancy. The labeler uses interval projection inspired by Desain and past-context prediction motivated by [Smith and Honing](https://pure.uva.nl/ws/files/4349178/62444_297302.pdf). It projects timing at multiple future positions and does not implement their original wavelet algorithm.

## Run labeling

Install PyYAML, then run from the repository root.

```sh
python3 -m pip install PyYAML
python3 label_data.py configs/experiment.yaml
```

Normalize corpus records to JSON Lines at the configured input path. Each line is an object with `window_id`, `song_id`, `split` (train, validation or test), and `events`, a list of objects with unique `id`, `instrument` (drums or bass) and `onset_s` relative to the window start. Event fields such as `pitch`, `duration_s`, `velocity` and `provenance` pass through. Add strictly increasing `beats_s` covering the window and `downbeats_s` from the same performance grid. Include the next beat at or beyond the right edge if available. Extra reference-path fields are preserved. Store paths relative to the repo root in local manifests. YAML holds all experiment knobs and path references. Data, labels, model weights and outputs are local artifacts.

## Nine-day plan

| Days | Milestone |
| --- | --- |
| 1–2 | Confirm corpus terms and usable takes. Map stem, chart and MIDI paths, group by song, export aligned 15-second windows. |
| 3 | Generate the three labels. Inspect swing subdivisions, timing offsets and attribution on several windows. |
| 4 | Test YuE2 on seed/continuation pairs and verify the representation and teacher compatibility. |
| 5–6 | Run fine-tuning and KD pilots, then compare held-out results with the seed-loop baseline. |
| 7–8 | Connect student inference to Ableton and test piano improvisation. |
| 9 | Complete evaluation, demo and shared writing. |
