"""Verify every packaged audio byte, duration, and shared five-second input."""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "release/manifest.json").read_text())
    for item in data["audio"]:
        path = ROOT / item["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], path
        wave, rate = sf.read(path, dtype="float32")
        assert rate == 32000 and wave.shape == (item["seconds"] * rate,), path
        assert np.isfinite(wave).all(), path
        if "seed_path" in item:
            seed, seed_rate = sf.read(ROOT / item["seed_path"], dtype="float32")
            assert seed_rate == rate
            np.testing.assert_array_equal(seed, wave[:5 * rate])
    print(f'Verified {len(data["audio"])} audio files and their hashes.')


if __name__ == "__main__":
    main()
