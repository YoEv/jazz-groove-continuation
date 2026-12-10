"""Portable entry points for the eight final study conditions. Prints commands by default."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("uniform", "weighted", "dual", "mixed", "continued", "next-onset", "small-continued", "distilled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--execute", action="store_true", help="Run training on the current CUDA machine")
    args = parser.parse_args()
    out = Path("outputs/reproduction")
    destination = out / args.arm
    windows = [row["window_id"] for row in json.loads((ROOT / "release/validation/listening-selection.json").read_text())]
    if args.arm in {"uniform", "weighted"}:
        command = [sys.executable, "train_musicgen_full.py", "--output", str(destination),
                   "--steps", "4000", "--stop-after-step", "3200", "--accumulation", "16",
                   "--batch-config", str(out / "no-historical-batch-report.json"),
                   "--codec-cache", str(out / "shared-codec-cache")]
        if args.arm == "uniform":
            command.append("--uniform-continuation-loss")
    else:
        command = [sys.executable, "ops/train_musicgen_dual_stem_teacher.py", "--output", str(destination),
                   "--validation-selection", "release/validation/fixed24.json", "--microbatch", "2",
                   "--render-windows", *windows]
        if args.arm != "dual":
            command.append("--mixed-output")
        if args.arm in {"continued", "next-onset"}:
            command += ["--continue-from", str(out / "mixed/checkpoint.pt"),
                        "--event-weight", ".1" if args.arm == "next-onset" else "0"]
        if args.arm in {"small-continued", "distilled"}:
            command += ["--small-pilot", "--listening-reference", str(out / "continued")]
            if args.arm == "distilled":
                teacher = ROOT / out / "continued/checkpoint.pt"
                digest = "SHA256_OF_REPRODUCED_TEACHER"
                if teacher.is_file():
                    with teacher.open("rb") as stream:
                        digest = hashlib.file_digest(stream, "sha256").hexdigest()
                elif args.execute:
                    parser.error("Run the continued arm first; its checkpoint is the distillation teacher")
                command += ["--kd-teacher", str(teacher.relative_to(ROOT)), "--kd-teacher-sha256", digest]
    print(shlex.join(command), flush=True)
    if args.execute:
        out.mkdir(parents=True, exist_ok=True)
        if args.arm in {"uniform", "weighted"} and (ROOT / out / "no-historical-batch-report.json").exists():
            parser.error("The portable recipe requires an absent batch report (microbatch 1, accumulation 16)")
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
