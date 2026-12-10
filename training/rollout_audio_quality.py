"""Screen matched groove rollouts for sustained, near-silent continuation."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ContinuationCheck:
    hard_failure: bool
    quiet_seconds: int
    longest_quiet_run: int
    rms_dbfs: list[float]
    reference_dbfs: list[float]

    def to_dict(self):
        return asdict(self)


def rms_dbfs(wave, sample_rate):
    audio = np.asarray(wave, dtype=np.float64)
    if sample_rate <= 0 or audio.shape != (10 * sample_rate,) or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono ten-second continuation")
    rms = np.sqrt(np.mean(np.square(audio.reshape(10, sample_rate)), axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-10))


def check_continuation(student, reference, sample_rate=32000):
    """Reject two adjacent seconds of near silence while the teacher is active.

    Both an absolute floor and a drop relative to the matched teacher are
    required. This diagnostic does not rate timing, fidelity, or musical quality.
    """
    actual = rms_dbfs(student, sample_rate)
    target = rms_dbfs(reference, sample_rate)
    quiet = (actual < -60.0) & (target >= -50.0) & (target - actual >= 25.0)
    run = longest = 0
    for second in quiet:
        run = run + 1 if second else 0
        longest = max(longest, run)
    return ContinuationCheck(longest >= 2, int(quiet.sum()), longest,
                             actual.tolist(), target.tolist())
