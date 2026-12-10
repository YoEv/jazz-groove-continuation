"""Recompute tables directly from the archived per-clip scores; no GPU required."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("baseline", "weighted", "dual", "mixed", "continued_control", "next_onset",
        "small_continued", "small_distilled")


def table(songs, accessor):
    print("| Model | First 2 s F1 | Full 10 s F1 | Continuity | Bar-grid F1 | Accent distance |")
    print("|---|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        rows = [accessor(song, arm) for song in songs]
        values = [mean(row[a][b] for row in rows) for a, b in
                  (("join", "f1"), ("seed_grid", "f1"), ("seed_grid", "cmlc"), ("annotated_grid", "f1"))]
        values.append(mean(row["groove_distance"] for row in rows))
        print("| " + arm + " | " + " | ".join(f"{value:.3f}" for value in values) + " |")


def main():
    data = json.loads((ROOT / "release/results/validation.json").read_text())
    print("Validation: eight compositions, one window and one draw per composition\n")
    table(data["songs"], lambda song, arm: song["versions"][arm])
    data = json.loads((ROOT / "release/results/listening-analysis.json").read_text())
    heldout = [song for song in data["songs"] if song["split"] in data["held_out_splits"]]
    assert len(heldout) == 3
    for index, temperature in enumerate(data["temperatures"]):
        print(f"\nListening Analysis: three held-out tracks, temperature {temperature}\n")
        keys = dict(zip(ARMS, ("0", "1", "2", "3", "4", "5", "6", "distilled")))
        table(heldout, lambda song, arm: song["models"][keys[arm]][index])


if __name__ == "__main__":
    main()
