"""Two aligned four-codebook targets backed by the original recorded stems."""
import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn

from training.full_dataset import FullDataset

STEMS = ("drums", "bass")
BOOKS_PER_STEM = 4
SEED_FRAMES = 250
SAMPLES_PER_FRAME = 640


class DualStemDataset(FullDataset):
    def audio(self, row, seed_only=False):
        duration = 5 if seed_only else 15
        tracks = []
        rate = row["sample_rate"]
        left, right, bass = row["source_stems"]
        for path in (left, right, bass):
            with sf.SoundFile(path) as stream:
                assert stream.samplerate == rate
                stream.seek(row["start_sample"])
                block = stream.read(duration * rate, dtype="float32", always_2d=True)
                assert len(block) == duration * rate
                tracks.append(block.mean(1))
        stems = np.stack((.25 * (tracks[0] + tracks[1]), .5 * tracks[2]))
        if rate != 32000:
            divisor = math.gcd(rate, 32000)
            stems = resample_poly(stems, 32000 // divisor, rate // divisor, axis=-1).astype("float32")
        assert stems.shape == (2, duration * 32000) and np.isfinite(stems).all()
        return stems

    def codes_many(self, rows, audio=None):
        selected = [None] * len(rows)
        missing = []
        for index, row in enumerate(rows):
            key = hashlib.sha256((row["window_id"] + "|dual-stem-v1").encode()).hexdigest()
            path = self.cache / f"{key}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as cached:
                    assert str(cached["window_id"]) == row["window_id"]
                    codes = cached["codes"].astype("int64")
                assert codes.shape == (8, 750) and codes.min() >= 0 and codes.max() < 2048
                selected[index] = torch.from_numpy(codes)
            else:
                missing.append((index, row, path))
        if not missing:
            return torch.stack(selected)

        def encode(waves):
            joined = np.concatenate(waves, axis=0)
            with torch.no_grad():
                values = torch.from_numpy(joined).to("cuda", torch.bfloat16)[:, None]
                encoding = self.encoder.encode(values, bandwidth=2.2).audio_codes
            assert encoding.shape[:3] == (1, 2 * len(waves), 4)
            return encoding[0].cpu().numpy().reshape(len(waves), 8, -1)

        for start in range(0, len(missing), 4):
            group = missing[start:start+4]
            prefix = encode([self.audio(row, seed_only=True) for _, row, _ in group])
            whole = encode([audio[i] if audio is not None else self.audio(row) for i, row, _ in group])
            assert prefix.shape[-1] == 250 and whole.shape[-1] == 750
            for local, (index, row, path) in enumerate(group):
                codes = np.concatenate((prefix[local], whole[local, :, SEED_FRAMES:]), axis=-1).astype("int16")
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream, window_id=np.asarray(row["window_id"]), codes=codes)
                tmp.replace(path)
                selected[index] = torch.from_numpy(codes.astype("int64"))
        return torch.stack(selected)


def extend_decoder(decoder):
    """Reuse the original trunk and initialize two distinct projection banks."""
    trunk = decoder.model.decoder
    original_embeddings = list(trunk.embed_tokens)
    original_heads = list(decoder.lm_heads)
    assert len(original_embeddings) == len(original_heads) == BOOKS_PER_STEM
    embeddings = nn.ModuleList(copy.deepcopy(layer) for _ in STEMS for layer in original_embeddings)
    heads = nn.ModuleList(copy.deepcopy(layer).float() for _ in STEMS for layer in original_heads)
    with torch.no_grad():
        for layer in embeddings:
            layer.weight.mul_(0.5)
    trunk.embed_tokens = embeddings
    decoder.lm_heads = heads
    trunk.num_codebooks = decoder.num_codebooks = decoder.config.num_codebooks = 8
    return nn.ModuleList(original_heads).requires_grad_(False)


def stem_replay_logits(logits, frames, stem):
    """Remove the second bank's four extra global delay positions."""
    begin = stem * BOOKS_PER_STEM
    output = logits.reshape(-1, 8, frames+7, logits.shape[-1])
    return output[:, begin:begin+4, begin:begin+frames+3].reshape(-1, frames+3, logits.shape[-1])
