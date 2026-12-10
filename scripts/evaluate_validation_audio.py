"""Re-run Beat This! and the five published metrics on the eight validation clips."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
SUFFIX = dict(baseline="uniform", weighted="weighted", dual="mix", mixed="mixed",
              continued_control="continued", next_onset="onset",
              small_continued="small-continued", small_distilled="small-distilled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, default=Path("artifacts/published-validation-audio"))
    parser.add_argument("--download", action="store_true", help="Download the original study audio (~115 MB)")
    parser.add_argument("--output", type=Path, default=Path("outputs/recomputed-validation.json"))
    args = parser.parse_args()
    expected = json.loads((ROOT / "release/results/audio-sources.json").read_text())
    args.audio_root.mkdir(parents=True, exist_ok=True)
    for item in expected:
        path = args.audio_root / item["file"]
        if not path.exists() and args.download:
            temporary = path.with_suffix(".partial")
            with urllib.request.urlopen(item["url"], timeout=60) as response:
                temporary.write_bytes(response.read())
            assert hashlib.sha256(temporary.read_bytes()).hexdigest() == item["sha256"], item["file"]
            temporary.replace(path)
        if not path.is_file():
            parser.error(f"Missing {path}; use --download to acquire the published clips")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path

    import numpy as np
    import torch
    from beat_this.inference import Audio2Beats
    from ops.evaluate_groove_pilot import read, grid_from_seed, pulse, flux_profile, distance, paired_summary
    reference = json.loads((ROOT / "release/results/validation.json").read_text())
    tracker = Audio2Beats(checkpoint_path="final0", device="cuda" if torch.cuda.is_available() else "cpu", dbn=False)
    songs = []
    for index, song in enumerate(reference["songs"], 1):
        seed = read(args.audio_root / f"{index}-uniform.wav")[:160000]
        beats, _ = tracker(seed, 32000)
        period, origin, grid = grid_from_seed(beats)
        profile = flux_profile(seed, 0, period, origin)
        versions = {}
        for arm, suffix in SUFFIX.items():
            wave = read(args.audio_root / f"{index}-{suffix}.wav")
            np.testing.assert_allclose(seed, wave[:160000], atol=2e-7, rtol=0)
            estimated, downbeats = tracker(wave, 32000)
            versions[arm] = dict(seed_grid=pulse(grid, estimated), join=pulse(grid, estimated, 5, 7),
                annotated_grid=pulse(np.array(song["annotated_beats"]), estimated),
                groove_distance=distance(profile, flux_profile(wave[160000:], 5, period, origin)),
                beats=estimated[estimated >= 5].tolist(), downbeats=downbeats[downbeats >= 5].tolist())
        songs.append(dict(title=song["title"], window_id=song["window_id"], versions=versions))
    result = dict(songs=songs, next_onset_vs_continued_control=paired_summary(songs, "continued_control")["next_onset"],
                  student_distilled_vs_continued=paired_summary(songs, "small_continued")["small_distilled"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
