"""Export the matched Small pilot's final distilled checkpoint for inference."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from safetensors.torch import save_file
import torch
from transformers import MusicgenForConditionalGeneration, MusicgenProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ops.render_teacher_rhythm_3200 import merge


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    arm = args.pilot / "distillation"
    spec = json.loads((arm / "specification.json").read_text())
    result = json.loads((arm / "result.json").read_text())
    paired = json.loads((args.pilot / "comparison.json").read_text())
    checkpoint = arm / "checkpoint.pt"
    state = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    assert paired["paired_windows"] and result["status"] == "complete"
    assert state["step"] == result["optimizer_updates"] == spec["steps"] == 200
    assert spec["model"] == "facebook/musicgen-small" and spec["kd_weight"] == .25
    assert spec["kd_teacher_sha256"] == paired["teacher_sha256"]
    assert (spec["rank"], spec["alpha"]) == (8, 16)
    opts = dict(revision=spec["revision"], local_files_only=True)
    model = MusicgenForConditionalGeneration.from_pretrained(spec["model"], dtype=torch.bfloat16, **opts).float().eval()
    adapter = state["trainable"]
    assert all(name.endswith(("lora_A", "lora_B")) for name in adapter)
    merge(model, adapter)
    args.output.mkdir(parents=True, exist_ok=False)
    model.half().save_pretrained(args.output, safe_serialization=True)
    MusicgenProcessor.from_pretrained(spec["model"], **opts).save_pretrained(args.output)
    save_file(adapter, args.output / "training-adapter.safetensors")
    reloaded = MusicgenForConditionalGeneration.from_pretrained(args.output, dtype=torch.float16, local_files_only=True)
    assert all(torch.equal(tensor, reloaded.state_dict()[name]) for name, tensor in model.state_dict().items())
    payload = dict(source_checkpoint_sha256=digest(checkpoint), training=spec,
                   decoder_parameters=sum(p.numel() for p in model.decoder.parameters()),
                   total_parameters=sum(p.numel() for p in model.parameters()),
                   adapter_parameters=sum(t.numel() for t in adapter.values()),
                   heldout_macro_nll=result["evaluation"]["macro_nll"]["mix"],
                   sources={p.name: dict(bytes=p.stat().st_size, sha256=digest(p))
                            for p in args.output.glob("*.safetensors")})
    (args.output / "provenance.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
