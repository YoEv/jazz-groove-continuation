"""Absolute continuation level supervision on decoded sampled codec tokens."""
import torch
import torch.nn.functional as F


def level_curves(wave, sample_rate=32000, *, seconds=10):
    """Return nonoverlapping 100-ms and 1-s log-RMS levels in dBFS."""
    if wave.ndim != 2 or seconds <= 0 or wave.shape[-1] != seconds * sample_rate or sample_rate % 10:
        raise ValueError("Expected a batch of mono continuations of the configured duration")
    power = wave.float().square()
    # A smooth floor near -60 dBFS keeps near-silence finite.
    return tuple(10 * (power.reshape(wave.shape[0], -1, size).mean(-1) + 1e-6).log10()
                 for size in (sample_rate // 10, sample_rate))


def compare_levels(generated, recorded, sample_rate=32000, *, seconds=10):
    actual = level_curves(generated, sample_rate, seconds=seconds)
    target = level_curves(recorded, sample_rate, seconds=seconds)
    differences = [a - b for a, b in zip(actual, target)]
    loss = torch.stack([F.smooth_l1_loss(d / 10, torch.zeros_like(d)) for d in differences]).mean()
    return loss, torch.stack([d.detach().abs().mean() for d in differences])


def sampled_embeddings(logits, codes, codebooks, seed_frames):
    """Hard sampled codec embeddings forward, soft replay derivative backward."""
    batch, books, frames = codes.shape
    vocab = logits.shape[-1]
    if len(codebooks) != books or logits.shape != (batch * books, frames + books - 1, vocab):
        raise ValueError("Replay logits and sampled delayed codes must align")
    logits = logits.reshape(batch, books, frames + books - 1, vocab)
    embedding = 0.0
    for book, table in enumerate(codebooks):
        table = table.detach().float()
        if table.ndim != 2 or table.shape[0] != vocab:
            raise ValueError("Codebook vocabulary does not match replay logits")
        hard = F.embedding(codes[:, book], table)
        aligned = logits[:, book, seed_frames + book:frames + book].float()
        soft = aligned.softmax(-1) @ table
        continuation = hard[:, seed_frames:] + (soft - soft.detach())
        embedding = embedding + torch.cat((hard[:, :seed_frames], continuation), dim=1)
    return embedding.transpose(1, 2)
