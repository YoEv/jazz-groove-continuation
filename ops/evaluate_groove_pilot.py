"""Paired seed-conditioned evaluation of the eight published validation windows."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path
import sys

import mir_eval
import numpy as np
from scipy.signal import stft
from scipy.spatial.distance import jensenshannon
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beat_this.inference import Audio2Beats
from training.full_dataset import FullDataset


RATE = 32_000
BOUNDARY = 5
END = 15
ARMS = ("baseline", "weighted", "dual")


def grid_from_seed(beats):
    assert len(beats) >= 4, beats
    period, origin = np.polyfit(np.arange(len(beats)), beats, 1)
    assert .18 < period < 1.5
    grid = origin + np.arange(-8, 100) * period
    return float(period), float(origin), grid[(grid >= BOUNDARY) & (grid < END)]


def pulse(reference, estimate, low=BOUNDARY, high=END):
    ref = reference[(reference >= low) & (reference < high)]
    est = estimate[(estimate >= low) & (estimate < high)]
    return dict(f1=float(mir_eval.beat.f_measure(ref, est)),
                cmlc=float(mir_eval.beat.continuity(ref, est)[0]), estimated_beats=len(est))


def flux_profile(audio, start, period, origin):
    freq, times, spec = stft(audio, RATE, nperseg=1024, noverlap=864)
    energy = np.log1p(100 * np.abs(spec))
    flux = np.maximum(0, np.diff(energy, axis=1))
    # Ignore frames that overlap the edge of the analysis excerpt.
    times = times[1:]
    keep = (times >= .032) & (times < len(audio) / RATE - .032)
    phase = ((times[keep] + start - origin) / period) % 2
    bands = []
    for low, high in ((35, 180), (180, 1500), (1500, 10000)):
        samples = flux[(freq >= low) & (freq < high)][:, keep].mean(axis=0)
        histogram = np.histogram(phase, bins=24, range=(0, 2), weights=samples)[0]
        bands.append((histogram + 1e-10) / (histogram.sum() + 24e-10))
    return np.asarray(bands)


def distance(a, b):
    return float(np.mean(jensenshannon(a, b, base=2, axis=1)))


def synth_groove(period, subdivision):
    wave = np.zeros(5 * RATE)
    click = np.random.default_rng(0).normal(size=256) * np.hanning(256)
    for time in np.arange(0, 5 - period, period):
        for offset, gain in ((0, 1.), (subdivision * period, .85)):
            start = int((.1 + time + offset) * RATE)
            if start + len(click) < len(wave):
                wave[start:start + len(click)] += gain * click
    return wave


def read(path):
    wave, rate = sf.read(path, dtype="float32")
    assert rate == RATE and wave.shape == (15 * RATE,) and np.isfinite(wave).all(), path
    return wave


def annotated_grid(row):
    with Path(row["bars_path"]).open(newline="") as stream:
        bars = list(csv.DictReader(stream))
    origin = row["start_sample"] / row["sample_rate"]
    downbeats = np.array([float(bar["start_time"]) - origin for bar in bars])
    quarter_count = row["numerator"] * 4 / row["denominator"]
    assert quarter_count.is_integer(), row["time_signature"]
    beats = np.concatenate([
        np.linspace(start, float(bar["end_time"]) - origin, int(quarter_count), endpoint=False)
        for start, bar in zip(downbeats, bars)
    ])
    return beats[(beats >= 5) & (beats < 15)], downbeats[(downbeats >= 5) & (downbeats < 15)]


def paired_summary(songs, reference_arm="baseline"):
    rng = np.random.default_rng(42)
    sample = rng.integers(0, len(songs), size=(10_000, len(songs)))
    output = {}
    arms = [name for name in songs[0]["versions"] if name not in {reference_arm, "recorded"}]
    for arm in arms:
        measures = {}
        for reference in ("seed_grid", "annotated_grid"):
            difference = np.array([song["versions"][arm][reference]["f1"] -
                                   song["versions"][reference_arm][reference]["f1"] for song in songs])
            measures[reference] = dict(
                mean_difference=float(difference.mean()),
                paired_bootstrap_95=np.quantile(difference[sample].mean(axis=1), [.025, .975]).tolist(),
                positive=int(np.count_nonzero(difference > 0)),
            )
        output[arm] = measures
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mixed-original", type=Path)
    parser.add_argument("--mixed-extra", type=Path)
    parser.add_argument("--candidate", nargs=2, action="append", default=[], metavar=("NAME", "RENDER_DIR"))
    parser.add_argument("--paired-reference", choices=("baseline", "mixed"), default="baseline")
    args = parser.parse_args()
    if bool(args.mixed_original) != bool(args.mixed_extra):
        parser.error("Provide both mixed render directories")
    if args.paired_reference == "mixed" and not args.mixed_original:
        parser.error("The mixed reference needs both original render directories")
    archive = Path("artifacts/gpu_archive")
    base = archive / "artifacts/full-corpus-stride1/labeled_validation.jsonl"
    original = FullDataset(base, None, None, args.output.parent / "unused-codec")
    rows = {row["window_id"]: row for row in original.rows}
    early_dual = Path("artifacts/teacher-dual-stem-3200-002/outputs/dual-stem")
    late = Path("artifacts/teacher-validation-eight-001-local")
    small_roots = (archive / "outputs/teacher-rhythm-3200-listening-001", late / "outputs/old-teachers")
    manifests = [json.loads((root / "result.json").read_text())["samples"] for root in small_roots]
    mixed = {}
    if args.mixed_original:
        for directory, step_field in ((args.mixed_original, "optimizer_updates"),
                                      (args.mixed_extra, "checkpoint_step")):
            rendered = json.loads((directory / "result.json").read_text())
            assert rendered["status"] == "complete" and rendered[step_field] == 3200
            for clip in rendered["evaluation"]["clips"]:
                window = clip["window_id"]
                assert window not in mixed
                mixed[window] = directory / clip["files"]["mix"]["audio"]
        assert len(mixed) == sum(map(len, manifests))
    candidates = {}
    for name, directory in args.candidate:
        assert name not in {"recorded", "baseline", "weighted", "dual", "mixed", *candidates}
        directory = Path(directory)
        rendered = json.loads((directory / "result.json").read_text())
        assert rendered["status"] == "complete"
        stems = {clip["window_id"]: directory / clip["files"]["mix"]["audio"]
                 for clip in rendered["evaluation"]["clips"]}
        assert len(stems) == sum(map(len, manifests))
        candidates[name] = stems
    model = Audio2Beats(checkpoint_path="final0", device="cuda" if torch.cuda.is_available() else "cpu", dbn=False)
    results, controls = [], []
    for index, (title, sample) in enumerate((*manifests[0].items(), *manifests[1].items()), 1):
        root = small_roots[index > 3]
        dual = (late / "dual") if index > 3 else early_dual
        row = rows[sample["window_id"]]
        waves = dict(baseline=read(root / sample["audio"]["uniform"]["file"]),
                     weighted=read(root / sample["audio"]["weighted"]["file"]),
                     dual=read(dual / f"3200-{index}-mix.wav"))
        if mixed:
            waves["mixed"] = read(mixed[row["window_id"]])
        for name, stems in candidates.items():
            waves[name] = read(stems[row["window_id"]])
        seed = waves["baseline"][:5 * RATE]
        real = original.audio(row)
        real[:5 * RATE] = original.audio(row, seed_only=True)
        for wave in (*waves.values(), real):
            np.testing.assert_allclose(seed, wave[:5 * RATE], atol=1e-7, rtol=0)
        seed_beats, _ = model(seed, RATE)
        period, phase_origin, grid = grid_from_seed(seed_beats)
        reference_beats, reference_downbeats = model(real, RATE)
        annotated_beats, annotated_downbeats = annotated_grid(row)
        seed_profile = flux_profile(seed, 0, period, phase_origin)
        record = dict(title=title, window_id=row["window_id"], bpm=60 / period,
                      seed_beats=seed_beats.tolist(), grid=grid.tolist(),
                      annotated_beats=annotated_beats.tolist(), annotated_downbeats=annotated_downbeats.tolist(),
                      versions={})
        for arm, wave in dict(recorded=real, **waves).items():
            estimates, downbeats = model(wave, RATE) if arm != "recorded" else (reference_beats, reference_downbeats)
            record["versions"][arm] = dict(
                seed_grid=pulse(grid, estimates), join=pulse(grid, estimates, 5, 7),
                recorded_grid=pulse(reference_beats, estimates),
                annotated_grid=pulse(annotated_beats, estimates),
                annotated_downbeat_f1=pulse(annotated_downbeats, downbeats)["f1"],
                groove_distance=distance(seed_profile, flux_profile(wave[5 * RATE:], 5, period, phase_origin)),
                beats=estimates[estimates >= 5].tolist(), downbeats=downbeats[downbeats >= 5].tolist(),
            )
        shifted = real.copy()
        shifted[5 * RATE:] = np.roll(real[5 * RATE:], int(period * RATE / 2))
        displaced, _ = model(shifted, RATE)
        controls.append(dict(title=title, recorded=pulse(grid, reference_beats)["f1"],
                             half_beat_shift=pulse(grid, displaced)["f1"],
                             annotated_recorded=pulse(annotated_beats, reference_beats)["f1"],
                             annotated_shifted=pulse(annotated_beats, displaced)["f1"]))
        results.append(record)
        print(title, "evaluated", flush=True)
    example = flux_profile(synth_groove(.5, 2/3), 0, .5, .1)
    changed = flux_profile(synth_groove(.5, .5), 0, .5, .1)
    result = dict(
        tracker=f"Beat This! {importlib.metadata.version('beat-this')} final0, no DBN",
        seconds=dict(seed=5, continuation=10), songs=results,
        paired_reference=args.paired_reference, paired=paired_summary(results, args.paired_reference),
        controls=dict(half_beat_shift=controls,
                      subdivision=dict(repeat=distance(example, example), altered=distance(example, changed))),
    )
    if {"next_onset", "continued_control"} <= candidates.keys():
        result["next_onset_vs_continued_control"] = paired_summary(results, "continued_control")["next_onset"]
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
