"""Download the single JazzSAMBA corpus and rebuild the frozen split/label manifests."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    def run(*args):
        subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    run("fetch_pilot_data.py", "--url",
        "https://zenodo.org/api/records/22943963/files/JazzSAMBA-catalog.zip/content",
        "--size", "13811", "--pattern", "catalog/*", "--output", "artifacts/source")
    run("training/fetch_full_corpus.py")
    run("training/full_corpus.py")
    run("training/audit_split_integrity.py")
    run("training/label_full_corpus.py")


if __name__ == "__main__":
    main()
