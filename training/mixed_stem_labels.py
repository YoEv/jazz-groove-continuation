"""Keep drum and bass rhythm supervision distinct for a shared mixed decoder."""
from pathlib import Path

import numpy as np
import torch

from literature_labels import labels_from_onsets
from training.full_dataset import FullDataset


def stem_weights(notes, offsets):
    """Recompute causal expectancy and attribution separately on each part."""
    weights = np.ones((2, 500), dtype=np.float32)
    for instrument, weight in enumerate(weights):
        mask = notes[:, 4] == instrument
        onsets = notes[mask, 0]
        if not np.any(onsets >= 5):
            continue
        trace = labels_from_onsets(onsets)
        microtiming = np.zeros(500, dtype=np.float32)
        frames = np.minimum(499, np.floor((onsets[onsets >= 5] - 5) * 50 + 1e-8).astype(int))
        np.maximum.at(microtiming, frames, np.abs(offsets[mask][onsets >= 5]))
        observed = trace["event_observed"]
        confidence = trace["attribution_weight"].sum(axis=1)
        weight += .10 * observed * (2 - trace["dynamic_probability"]) * confidence
        weight += .05 * observed * np.minimum(microtiming / .035, 1)
    assert np.isfinite(weights).all() and weights.min() >= 1
    return weights


class MixedStemDataset(FullDataset):
    def __init__(self, manifest, processor, encoder, cache):
        super().__init__(manifest, processor, encoder, cache)
        self.rhythm_cache = Path(cache).parent / "stem-rhythm-cache"
        self.rhythm_cache.mkdir(exist_ok=True)

    def codes_many(self, rows):
        # The mixed codec and source audio are identical to the original teacher.
        chunks = (rows[start:start + 4] for start in range(0, len(rows), 4))
        encode = super().codes_many
        return torch.cat([encode(chunk) for chunk in chunks])

    def part_weights(self, row):
        path = self.rhythm_cache / (row["window_id"] + ".npy")
        if path.is_file():
            weights = np.load(path, allow_pickle=False)
        else:
            with np.load(row["labels_path"], allow_pickle=False) as item:
                assert str(item["label_version"]) == row["label_version"]
                assert str(item["window_id"]) == row["window_id"]
                weights = stem_weights(item["notes"], item["note_microtiming_seconds"])
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.save(stream, weights, allow_pickle=False)
            temporary.replace(path)
        assert weights.shape == (2, 500) and np.isfinite(weights).all()
        return torch.from_numpy(weights)

    def weights(self, row):
        return self.part_weights(row).amax(dim=0)
