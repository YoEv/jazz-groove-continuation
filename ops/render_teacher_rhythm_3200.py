"""Render matched 10-second continuations from both step-3200 Large adapters."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from training.codec_policy_rollout import sample_codes
from training.full_dataset import FullDataset, prompt_for
from training.musicgen_adapter import attach_lora

MODEL = "facebook/musicgen-large"
REVISION = "15ccdc92099879e47b6da12c350cdb71d4eab3ca"
TRACKS = [
    ("Blue Skies", "08-blue_skies-preferred-000092"),
    ("Au Privave", "05-au_privave-preferred-000055"),
    ("Impressions", "20-impressions-preferred-000051"),
]
ARMS = {
    "uniform": ("teacher-rhythm-control-3200/outputs/uniform/step-3200.pt",
                "53abe64c6301876c6fa5c20c4a551783d3f4a014e04cdd1d6e8c02502ab42b91"),
    "weighted": ("outputs/musicgen-full-labels-4000-001/step-3200.pt",
                 "46dd55e7463c93dcb52e6435933d249c65372a5cc3490105d5631c0b9b3ddf70"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.no_grad()
def merge(model, adapter):
    names = attach_lora(model.decoder, 8, 16, 0)
    loaded = model.decoder.load_state_dict(adapter, strict=False)
    assert not loaded.unexpected_keys and not any("lora_" in key for key in loaded.missing_keys)
    for name in names:
        parent, _, attribute = name.rpartition(".")
        module = model.decoder.get_submodule(name)
        base = module.base
        base.weight.copy_(base.weight.float() + (module.lora_B @ module.lora_A) * module.scale)
        setattr(model.decoder.get_submodule(parent), attribute, base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specification", type=Path, required=True)
    spec = json.loads(parser.parse_args().specification.read_text())
    tracks = spec.get("tracks", TRACKS)
    out = Path("outputs") / spec["session_id"]
    out.mkdir()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    data = FullDataset(Path("artifacts/full-corpus-stride1/validation.jsonl"), processor, None,
                       out / "unused-codec-cache")
    index = {row["window_id"]: row for row in data.rows}
    rows = [index[key] for _, key in tracks]
    inputs = json.loads(Path("artifacts/musicgen-event-rl-inputs-001/inputs.json").read_text())
    frozen = {row["window_id"]: row for row in inputs["validation"]}
    seed_codes = []
    for row in rows:
        with np.load(frozen[row["window_id"]]["codes"], allow_pickle=False) as clip:
            assert str(clip["window_id"]) == row["window_id"]
            seed_codes.append(clip["codes"][:, :250].astype("int64"))
    seed = torch.from_numpy(np.stack(seed_codes)).cuda()
    waves = [data.audio(row, seed_only=True) for row in rows]
    text = processor(text=[prompt_for(row) for row in rows], padding=True, return_tensors="pt")
    mask = text.attention_mask.cuda()
    samples = {title: dict(window_id=key, audio={}) for title, key in tracks}
    for arm, (filename, digest) in ARMS.items():
        tick = time.monotonic()
        path = Path(filename)
        assert sha(path) == digest, path
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert state["step"] == 3200
        model = MusicgenForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="eager",
            local_files_only=True,
        ).cuda().eval().requires_grad_(False)
        merge(model, state["adapter"])
        del state
        with torch.inference_mode():
            hidden = model.text_encoder(input_ids=text.input_ids.cuda(), attention_mask=mask).last_hidden_state
            hidden = model.enc_to_dec_proj(hidden)
        batch_size = spec.get("batch_size", len(rows))
        generator = torch.Generator(device="cuda").manual_seed(spec["sample_seed"])
        decoded = []
        for start in range(0, len(rows), batch_size):
            stop = start + batch_size
            prefix_codes = seed[start:stop]

            def forward(ids, past, use_cache):
                return model.decoder(input_ids=ids, encoder_hidden_states=hidden[start:stop],
                                     encoder_attention_mask=mask[start:stop],
                                     past_key_values=past, use_cache=use_cache)

            emitted = sample_codes(forward, prefix_codes, 500, 2048, generator)
            assert torch.equal(emitted["codes"][:, :, :250], prefix_codes)
            assert bool((emitted["valid"].sum(1) == 2000).all())
            with torch.inference_mode():
                audio = model.audio_encoder.float().decode(
                    emitted["codes"][None], audio_scales=[None] * len(prefix_codes),
                ).audio_values[:, 0].float().cpu().numpy()
            decoded.append(audio)
        audio = np.concatenate(decoded)
        assert audio.shape == (len(tracks), 480000) and np.isfinite(audio).all()
        for n, ((title, _), prefix, continuation) in enumerate(
            zip(tracks, waves, audio[:, 160000:]), spec.get("first_index", 1)
        ):
            target = out / f"{n}-{arm}.wav"
            sf.write(target, np.concatenate((prefix, continuation)), 32000, subtype="FLOAT")
            readback, sr = sf.read(target, dtype="float32")
            assert sr == 32000 and np.array_equal(readback[:160000], prefix)
            samples[title]["audio"][arm] = dict(file=target.name, sha256=sha(target))
        print(arm, "rendered", round(time.monotonic()-tick, 2), flush=True)
        del model, hidden
        torch.cuda.empty_cache()
    result = dict(status="complete", optimizer_updates=0, musicgen_rl_updates=0,
                  step=3200, seed=spec["sample_seed"], models=ARMS, samples=samples)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
