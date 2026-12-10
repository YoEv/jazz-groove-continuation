"""Next drum/bass onset supervision at an isolated audio-prefix boundary."""
import numpy as np
import torch


SEED_SECONDS = 5
FRAMES_PER_SECOND = 50
HORIZON_FRAMES = 50
ROLE_COUNT = 3
NO_EVENT = HORIZON_FRAMES * ROLE_COUNT
CLASSES = NO_EVENT + 1


def valid_next_onsets(notes, observed):
    """Marginalize the next-event labels consistent with the observed tracks."""
    allowed = np.ones(CLASSES, dtype=bool)
    frame = np.repeat(np.arange(HORIZON_FRAMES), ROLE_COUNT)
    role = np.tile(np.array([1, 2, 3]), HORIZON_FRAMES)
    for instrument, available in enumerate(observed):
        if not available:
            continue
        onset = notes[notes[:, 4] == instrument, 0]
        in_horizon = onset[(onset >= SEED_SECONDS) & (onset < SEED_SECONDS + 1)]
        if in_horizon.size:
            first = min(HORIZON_FRAMES - 1,
                        int(np.floor((in_horizon.min() - SEED_SECONDS) * FRAMES_PER_SECOND + 1e-8)))
            contains = (role & (1 << instrument)) != 0
            allowed[:NO_EVENT] &= ((frame == first) & contains) | ((frame < first) & ~contains)
            allowed[NO_EVENT] = False
        else:
            allowed[:NO_EVENT] &= (role & (1 << instrument)) == 0
    assert allowed.any()
    return allowed


def read_support(row):
    with np.load(row["labels_path"], allow_pickle=False) as item:
        assert str(item["window_id"]) == row["window_id"]
        return torch.from_numpy(valid_next_onsets(
            item["notes"], (bool(row["drums_midi"]), bool(row["bass_midi"])),
        ))


def next_onset_loss(logits, allowed):
    """Negative log mass of consistent classes, zero with both tracks missing."""
    assert logits.shape == allowed.shape and logits.shape[-1] == CLASSES
    scores = logits.float()
    return (scores.logsumexp(dim=-1) -
            scores.masked_fill(~allowed, -torch.inf).logsumexp(dim=-1)).mean()
