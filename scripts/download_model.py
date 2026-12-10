"""Download only the selected standalone KD200 release, without old checkpoints."""
import argparse
from pathlib import Path

MODEL = "Dev4IC/jazz-groove-small-kd200"
REVISION = "3a706457348d21e1ba11adf2b8143f63d2162eb0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/kd200"))
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL, revision=REVISION, local_dir=args.output,
                      allow_patterns=["*.json", "*.model", "README.md", "model.safetensors"])
    print(args.output.resolve())


if __name__ == "__main__":
    main()
