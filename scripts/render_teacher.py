"""Render a newly trained uniform/weighted Large checkpoint without archival paths or hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261350)
    args = parser.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    from ops.render_teacher_rhythm_3200 import MODEL, REVISION, merge
    from training.full_dataset import FullDataset, prompt_for
    from training.codec_policy_rollout import sample_codes

    args.output.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = MusicgenForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="eager",
        local_files_only=True).cuda().eval().requires_grad_(False)
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    assert state["step"] == 3200
    merge(model, state["adapter"])
    data = FullDataset("artifacts/full-corpus-stride1/labeled_validation.jsonl", processor,
                       model.audio_encoder, args.output / "codec-cache")
    by_id = {row["window_id"]: row for row in data.rows}
    selection = json.loads(Path("release/validation/listening-selection.json").read_text())
    clips = []
    with torch.inference_mode():
        for index, item in enumerate(selection, 1):
            row = by_id[item["window_id"]]
            codes = data.codes(row)[None, :, :250].cuda()
            text = processor(text=[prompt_for(row)], return_tensors="pt").to("cuda")
            hidden = model.enc_to_dec_proj(model.text_encoder(**text).last_hidden_state)

            def forward(ids, past, use_cache):
                return model.decoder(input_ids=ids, encoder_hidden_states=hidden,
                                     encoder_attention_mask=text.attention_mask,
                                     past_key_values=past, use_cache=use_cache)

            sampled = sample_codes(forward, codes, 500, 2048,
                                   torch.Generator(device="cuda").manual_seed(args.seed + index))
            model.audio_encoder.float()
            wave = model.audio_encoder.decode(sampled["codes"][None], audio_scales=[None]).audio_values[0, 0].float().cpu().numpy()
            model.audio_encoder.bfloat16()
            wave[:160000] = data.audio(row, seed_only=True)
            assert wave.shape == (480000,) and np.isfinite(wave).all()
            file = f"{index}.wav"
            sf.write(args.output / file, wave, 32000, subtype="FLOAT")
            clips.append(dict(window_id=row["window_id"], file=file))
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    (args.output / "render.json").write_text(json.dumps(dict(checkpoint_sha256=digest, seed=args.seed,
        note="Per-window seeds; archival batched draws are not byte-identical.", clips=clips), indent=2) + "\n")


if __name__ == "__main__":
    main()
