"""Train MusicGen Large with mixed or distinct drum and bass codec outputs."""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoProcessor, MusicgenForConditionalGeneration, MusicgenProcessor

from training.codec_policy_rollout import sample_codes
from training.continuation_loudness import compare_levels, sampled_embeddings
from training.dual_stem import DualStemDataset, STEMS, SAMPLES_PER_FRAME, SEED_FRAMES, extend_decoder, stem_replay_logits
from training.full_dataset import prompt_for
from training.label_losses import label_weighted_loss
from training.musicgen_adapter import attach_lora, delay_targets, disable_backbone_dropout

MODEL = "facebook/musicgen-large"
REVISION = "15ccdc92099879e47b6da12c350cdb71d4eab3ca"
SMALL_MODEL = "facebook/musicgen-small"
SMALL_REVISION = "4c8334b02c6ec4e8664a91979669a501ec497792"
TRACKS = ("08-blue_skies-preferred-000092", "05-au_privave-preferred-000055", "20-impressions-preferred-000051")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--render-checkpoint", type=Path)
    parser.add_argument("--render-windows", nargs="+", default=TRACKS)
    parser.add_argument("--render-first-index", type=int, default=1)
    parser.add_argument("--mixed-output", action="store_true")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--continue-from", type=Path)
    parser.add_argument("--event-weight", type=float, default=0.)
    parser.add_argument("--small-pilot", action="store_true")
    parser.add_argument("--kd-teacher", type=Path)
    parser.add_argument("--kd-teacher-sha256", default="fb888891dc8633789795948c14902c62e9482333505d90995f8d592e274f10e5",
                        help="Expected teacher digest; explicitly pin a newly reproduced teacher")
    parser.add_argument("--validation-selection", type=Path,
                        default=Path("artifacts/musicgen-event-rl-inputs-001/inputs.json"),
                        help="JSON with a validation list of the 24 frozen window IDs")
    parser.add_argument("--listening-reference", type=Path)
    args = parser.parse_args()
    if args.continue_from and (not args.mixed_output or args.render_checkpoint):
        parser.error("--continue-from is for mixed-output training")
    if not math.isfinite(args.event_weight) or args.event_weight < 0 or (
        args.event_weight and not args.continue_from
    ):
        parser.error("--event-weight requires --continue-from and a finite nonnegative value")
    if args.small_pilot and (not args.mixed_output or args.continue_from or args.render_checkpoint):
        parser.error("--small-pilot requires fresh or resumed mixed-output Small training")
    if (args.kd_teacher or args.listening_reference) and not args.small_pilot:
        parser.error("The distillation and listening references require --small-pilot")
    if args.mixed_output:
        from training.mixed_stem_labels import MixedStemDataset
        dataset_type = MixedStemDataset
        output_names = ("mix",)
    else:
        dataset_type = DualStemDataset
        output_names = STEMS
    channels = len(output_names)
    out = args.output
    out.mkdir(parents=True, exist_ok=args.resume)
    spec = dict(steps=3200, seed=42, batch=16, microbatch=args.microbatch, learning_rate=1e-5,
                rank=8, alpha=16, kl_weight=.1, loudness_weight=.1,
                loudness_interval=8, loudness_seconds=2, save_every=50,
                validation_every=200, revision=REVISION)
    if args.mixed_output:
        spec.update(output="mono_mix", rhythm_weights="max_of_independent_drum_and_bass_v4",
                    frozen_output_heads=True, pilot_validation_steps=[50, 100],
                    max_pilot_nll_regression=.05)
    if args.continue_from:
        with args.continue_from.open("rb") as stream:
            parent_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        spec.update(steps=200, learning_rate=3e-6, warmup_steps=10,
                    event_weight=args.event_weight, parent_sha256=parent_hash, parent_step=3200,
                    event_context_seconds=5, event_horizon_seconds=1)
    if args.small_pilot:
        spec.update(model=SMALL_MODEL, revision=SMALL_REVISION, steps=200, batch=8,
                    learning_rate=1e-5, warmup_steps=10, kd_temperature=2.0,
                    kd_weight=.25 if args.kd_teacher else 0., max_pilot_nll_regression=.20)
        if args.kd_teacher:
            with args.kd_teacher.open("rb") as stream:
                spec["kd_teacher_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.resume:
        previous = json.loads((out / "specification.json").read_text())
        if args.mixed_output:
            previous["microbatch"] = spec["microbatch"]
        assert previous == spec
        write_json(out / "specification.json", spec)
    else:
        write_json(out / "specification.json", spec)
    update = 0

    def progress(phase, **extra):
        entry = dict(phase=phase, step=update, target=spec["steps"], **extra)
        write_json(out / "progress.json", entry)
        print(json.dumps(entry), flush=True)

    try:
        progress("loading_original_trunk")
        order_rng = random.Random(spec["seed"])
        torch.manual_seed(spec["seed"])
        processor_type = MusicgenProcessor if args.mixed_output else AutoProcessor
        model_id = spec.get("model", MODEL)
        processor = processor_type.from_pretrained(model_id, revision=spec["revision"], local_files_only=True)
        model = MusicgenForConditionalGeneration.from_pretrained(
            model_id, revision=spec["revision"], torch_dtype=torch.bfloat16, attn_implementation="eager",
            local_files_only=True,
        ).cuda().eval().requires_grad_(False)
        teacher = None
        if args.kd_teacher:
            from ops.render_teacher_rhythm_3200 import merge
            progress("loading_frozen_distillation_teacher")
            teacher_processor = MusicgenProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
            teacher = MusicgenForConditionalGeneration.from_pretrained(
                MODEL, revision=REVISION, torch_dtype=torch.bfloat16, attn_implementation="eager",
                local_files_only=True,
            ).eval().requires_grad_(False)
            state = torch.load(args.kd_teacher, map_location="cpu", weights_only=True, mmap=True)
            assert state["step"] == 200 and "event_head" not in state
            expected = args.kd_teacher_sha256
            assert spec["kd_teacher_sha256"] == expected
            small_codec = model.audio_encoder.state_dict()
            for key, value in teacher.audio_encoder.state_dict().items():
                assert torch.equal(value, small_codec[key].cpu()), f"Codec tensors differ at {key}"
            assert teacher.decoder.config.num_codebooks == model.decoder.config.num_codebooks == 4
            teacher.decoder.cuda()
            merge(teacher, state["trainable"])
            teacher.decoder.requires_grad_(False)
            teacher.text_encoder.cuda()
            teacher.enc_to_dec_proj.cuda()
            del state, small_codec
            teacher.audio_encoder = None
            progress("distillation_codecs_matched")
        decoder = model.decoder
        disable_backbone_dropout(decoder)
        if args.small_pilot:
            torch.manual_seed(spec["seed"])
        names = attach_lora(decoder, spec["rank"], spec["alpha"], 0)
        adapters = [decoder.get_submodule(name) for name in names]
        if not args.mixed_output:
            reference_heads = extend_decoder(decoder)
            decoder.lm_heads.requires_grad_(True)
        decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        trainable = {name: p for name, p in decoder.named_parameters() if p.requires_grad}
        assert sum(name.startswith("lm_heads.") for name in trainable) == (0 if args.mixed_output else 8)
        event_head = None
        parameters = list(trainable.values())
        if args.event_weight:
            from training.next_onset import CLASSES, next_onset_loss, read_support
            size = decoder.config.hidden_size
            event_head = torch.nn.Sequential(torch.nn.LayerNorm(size), torch.nn.Linear(size, CLASSES)).cuda()
            parameters.extend(event_head.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=spec["learning_rate"], betas=(.9, .95),
                                      weight_decay=.01, fused=True)
        codec = model.audio_encoder
        assert codec.config.sampling_rate == 32000 and not codec.config.normalize and codec.config.chunk_length_s is None
        quantizer = copy.deepcopy(codec.quantizer).float().eval().requires_grad_(False)
        audio_decoder = copy.deepcopy(codec.decoder).float().eval().requires_grad_(False)
        for child in audio_decoder.modules():
            if isinstance(child, torch.nn.LSTM):
                assert child.dropout == 0
                child.train()
        tables = tuple(layer.codebook.embed for layer in quantizer.layers[:4])

        base = Path("artifacts/full-corpus-stride1")
        cache = out.parent / "shared-small-codec-cache" if args.small_pilot else out / "codec-cache"
        dataset = dataset_type(base / "labeled_train.jsonl", processor, codec, cache)
        validation = dataset_type(base / "labeled_validation.jsonl", processor, codec, cache)
        assert len(dataset.rows) == 45915
        assert not {row["song_id"] for row in dataset.rows} & {row["song_id"] for row in validation.rows}
        val_index = {row["window_id"]: row for row in validation.rows}
        request = json.loads(args.validation_selection.read_text())
        val_rows = [val_index[item["window_id"]] for item in request["validation"]]
        assert len(val_rows) == 24 and len({r["song_id"] for r in val_rows}) == 8
        if args.render_checkpoint:
            val_rows = [val_index[key] for key in args.render_windows]
        progress("encoding_validation_stems", windows=len(val_rows))
        if args.render_checkpoint:
            val_codes = torch.stack([validation.codes_many([row])[0] for row in val_rows])
        else:
            val_codes = validation.codes_many(val_rows)
        known = {row["window_id"]: codes for row, codes in zip(val_rows, val_codes)}

        features = {}
        teacher_features = {}

        @torch.no_grad()
        def condition(rows, for_teacher=False):
            owner = teacher if for_teacher else model
            tokenizer = teacher_processor if for_teacher else processor
            cache = teacher_features if for_teacher else features
            items = []
            for row in rows:
                caption = prompt_for(row)
                if caption not in cache:
                    text = tokenizer(text=[caption], return_tensors="pt")
                    mask = text.attention_mask.cuda()
                    hidden = owner.text_encoder(input_ids=text.input_ids.cuda(), attention_mask=mask).last_hidden_state
                    projection = getattr(owner, "enc_to_dec_proj", None)
                    cache[caption] = (projection(hidden) if projection is not None else hidden)[0], mask[0]
                items.append(cache[caption])
            return tuple(torch.nn.utils.rnn.pad_sequence([item[i] for item in items], batch_first=True)
                         for i in range(2))

        @torch.no_grad()
        def teacher_logits(ids, rows):
            hidden, mask = condition(rows, for_teacher=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return teacher.decoder(input_ids=ids, encoder_hidden_states=hidden,
                                       encoder_attention_mask=mask, use_cache=False).logits

        def forward(ids, conditioning, past=None, cache=False):
            hidden, mask = conditioning
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return decoder(input_ids=ids, encoder_hidden_states=hidden, encoder_attention_mask=mask,
                               past_key_values=past, use_cache=cache)

        def forward_with_event(ids, conditioning):
            boundary = []

            def capture(_module, _inputs, output):
                boundary.append(output.last_hidden_state[:, SEED_FRAMES].float())

            hook = decoder.model.register_forward_hook(capture)
            try:
                logits = forward(ids, conditioning).logits
            finally:
                hook.remove()
            assert len(boundary) == 1
            return logits, event_head(boundary[0])

        @contextmanager
        def disable_adapters():
            try:
                for module in adapters:
                    module.adapter_scale = 0.
                yield
            finally:
                for module in adapters:
                    module.adapter_scale = 1.

        @torch.no_grad()
        def frozen_reference(ids, conditioning):
            hidden, mask = conditioning
            with disable_adapters(), torch.autocast("cuda", dtype=torch.bfloat16):
                if args.mixed_output:
                    return forward(ids, conditioning).logits
                result = decoder.model(input_ids=ids, encoder_hidden_states=hidden,
                                       encoder_attention_mask=mask, use_cache=False).last_hidden_state
                one_bank = [head(result) for head in reference_heads]
                distribution = torch.stack(one_bank + one_bank, dim=1)
                return distribution.flatten(0, 1)

        def generate(prefix, conditioning, frames, seed):
            decoder.eval()
            generator = torch.Generator(device="cuda").manual_seed(seed)
            sampled = sample_codes(lambda ids, past, cache: forward(ids, conditioning, past, cache),
                                   prefix, frames, 2048, generator)
            assert torch.equal(sampled["codes"][:, :, :prefix.shape[-1]], prefix)
            assert bool((sampled["valid"].sum(1) == 4 * channels * frames).all())
            return sampled["codes"]

        def native_latents(ids):
            return quantizer.decode(ids.transpose(0, 1))

        @torch.no_grad()
        def evaluate(name, render=False):
            decoder.eval()
            all_scores = {}
            event_scores = []
            for row, codes in zip(val_rows, val_codes):
                inputs, labels = delay_targets(codes[None].cuda(), SEED_FRAMES, 2048)
                conditioning = condition([row])
                if event_head is None:
                    output = forward(inputs, conditioning).logits.float()
                else:
                    output, event = forward_with_event(inputs, conditioning)
                    output = output.float()
                    event_scores.append(float(next_onset_loss(event, read_support(row)[None].cuda())))
                target = labels[0].transpose(0, 1)
                nll = F.cross_entropy(output.flatten(0, 1), target.reshape(-1), ignore_index=-100,
                                      reduction="none").reshape_as(target)
                per_book = nll.sum(-1) / target.ne(-100).sum(-1)
                all_scores.setdefault(row["song_id"], []).append(per_book.reshape(channels, 4).mean(-1).cpu().tolist())
            means = {song: np.mean(values, axis=0).tolist() for song, values in all_scores.items()}
            outcome = dict(per_song_nll=means, macro_nll=dict(zip(output_names, np.mean(list(means.values()), axis=0).tolist())))
            if event_scores:
                outcome["next_onset_nll"] = float(np.mean(event_scores))
            if render:
                clips = []
                for index, key in enumerate(args.render_windows, args.render_first_index):
                    row = val_index[key]
                    prefix = known[key][None, :, :SEED_FRAMES].cuda()
                    sampled = generate(prefix, condition([row]), 500, 20261420 + index)
                    stems = audio_decoder(native_latents(sampled.reshape(channels, 4, 750)))[:, 0]
                    originals = validation.audio(row).reshape(channels, -1)
                    assert stems.shape == (channels, 480000) and torch.isfinite(stems).all()
                    _, errors = zip(*(compare_levels(stems[i:i+1, 160000:],
                                                   torch.from_numpy(originals[i:i+1, 160000:]).cuda())
                                       for i in range(channels)))
                    generated = stems.float().cpu().numpy()
                    generated[:, :160000] = validation.audio(row, seed_only=True)
                    files = {}
                    for stem_index, stem in enumerate(output_names):
                        path = out / f"{name}-{index}-{stem}.wav"
                        sf.write(path, generated[stem_index], 32000, subtype="FLOAT")
                        readback, rate = sf.read(path, dtype="float32")
                        assert rate == 32000 and np.array_equal(generated[stem_index], readback)
                        files[stem] = dict(audio=path.name, error_100ms_db=float(errors[stem_index][0]),
                                           error_1s_db=float(errors[stem_index][1]))
                        if args.listening_reference:
                            from training.rollout_audio_quality import check_continuation
                            reference, rate = sf.read(args.listening_reference / f"0200-{index}-mix.wav",
                                                      dtype="float32")
                            assert rate == 32000
                            np.testing.assert_allclose(reference[:160000], generated[stem_index, :160000],
                                                       atol=1e-7, rtol=0)
                            gate = check_continuation(generated[stem_index, 160000:], reference[160000:])
                            files[stem]["audio_gate"] = gate.to_dict()
                    if not args.mixed_output:
                        sf.write(out / f"{name}-{index}-mix.wav", generated.sum(0), 32000, subtype="FLOAT")
                    clips.append(dict(window_id=key, files=files))
                outcome["clips"] = clips
            write_json(out / f"validation-{name}.json", outcome)
            return outcome

        if args.render_checkpoint:
            state = torch.load(args.render_checkpoint, map_location="cpu", weights_only=True, mmap=True)
            assert state["step"] == spec["steps"] and set(state["trainable"]) == set(trainable)
            decoder.load_state_dict(state["trainable"], strict=False)
            del state
            update = spec["steps"]
            progress("rendering_full_validation")
            result = evaluate(f"{update:04d}", render=True)
            write_json(out / "result.json", dict(status="complete", checkpoint_step=update,
                                                 optimizer_updates=0, evaluation=result))
            progress("complete")
            return

        order = list(range(len(dataset.rows)))
        order_rng.shuffle(order)
        position = 0
        loudness_updates = 0
        if args.resume:
            state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
            update = state["step"]
            assert 0 < update < spec["steps"]
            assert set(state["trainable"]) == set(trainable)
            decoder.load_state_dict(state["trainable"], strict=False)
            if event_head is not None:
                event_head.load_state_dict(state["event_head"])
            optimizer.load_state_dict(state["optimizer"])
            order, position = state["order"], state["position"]
            order_rng.setstate(state["data_rng"])
            torch.set_rng_state(state["torch_rng"])
            torch.cuda.set_rng_state_all(state["cuda_rng"])
            loudness_updates = state["loudness_updates"]
            del state
            log_path = out / "training.jsonl"
            old = log_path.read_text().splitlines()
            log_path.write_text("".join(line+"\n" for line in old if json.loads(line)["step"] <= update))
            progress("resumed", loudness_updates=loudness_updates)
        else:
            if args.continue_from:
                parent = torch.load(args.continue_from, map_location="cpu", weights_only=True, mmap=True)
                assert parent["step"] == spec["parent_step"] and set(parent["trainable"]) == set(trainable)
                decoder.load_state_dict(parent["trainable"], strict=False)
                order, position = parent["order"], parent["position"]
                order_rng.setstate(parent["data_rng"])
                del parent
                progress("loaded_parent", parent_step=spec["parent_step"])
            progress("validating_initialized_heads")
            evaluate("0000")
        batch_size, micro = spec["batch"], spec["microbatch"]

        def save_checkpoint(step):
            state = dict(step=step, trainable={name: value.detach().cpu() for name, value in trainable.items()},
                         optimizer=optimizer.state_dict(), order=order, position=position,
                         data_rng=order_rng.getstate(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all(), loudness_updates=loudness_updates)
            if event_head is not None:
                state["event_head"] = {name: value.detach().cpu() for name, value in event_head.state_dict().items()}
            path = out / "checkpoint.tmp"
            torch.save(state, path)
            path.replace(out / "checkpoint.pt")

        def waveform_loss(row, input_codes, step):
            conditioning = condition([row])
            # Cover different points in the 10-second target. The short
            # rollout sees recorded history only up to its chosen boundary.
            frames = spec["loudness_seconds"] * 50
            offset = ((step // spec["loudness_interval"]) * frames) % 500
            seen_frames = SEED_FRAMES + offset
            sampled = generate(input_codes[:, :, :seen_frames], conditioning, frames, spec["seed"] + step)
            decoder.train()
            inputs, _ = delay_targets(sampled, seen_frames, 2048)
            replay = forward(inputs, conditioning).logits
            if args.mixed_output:
                latent = sampled_embeddings(replay, sampled, tables, seen_frames)
            else:
                embeddings = []
                for stem in range(channels):
                    local = stem_replay_logits(replay, sampled.shape[-1], stem)
                    embeddings.append(sampled_embeddings(local, sampled[:, stem*4:stem*4+4], tables, seen_frames))
                latent = torch.cat(embeddings)
            if loudness_updates == 0:
                torch.testing.assert_close(latent.detach(), native_latents(sampled.reshape(channels, 4, -1)), rtol=0, atol=0)
            waveform = checkpoint(audio_decoder, latent, use_reentrant=False)[:, 0]
            start = seen_frames * SAMPLES_PER_FRAME
            stop = (seen_frames + frames) * SAMPLES_PER_FRAME
            target = torch.from_numpy(dataset.audio(row).reshape(channels, -1)[:, start:stop]).cuda()
            losses, errors, norms = [], [], []
            for stem in range(channels):
                loss, error = compare_levels(waveform[stem:stem+1, start:stop],
                                             target[stem:stem+1], seconds=spec["loudness_seconds"])
                gradient = torch.autograd.grad(loss, replay, retain_graph=True)[0]
                norm = float(gradient.float().norm())
                assert math.isfinite(norm) and norm > 0, f"No waveform gradient for {output_names[stem]}"
                losses.append(gradient)
                errors.append(error.cpu().tolist())
                norms.append(norm)
            replay.backward(sum(losses) * (spec["loudness_weight"] / channels))
            return dict(error_db=dict(zip(output_names, errors)), logit_grad_norm=dict(zip(output_names, norms)),
                        offset_frames=offset)

        with (out / "training.jsonl").open("a", buffering=1) as log:
            for step in range(update + 1, spec["steps"] + 1):
                started_step = time.monotonic()
                rows = []
                for _ in range(batch_size):
                    if position == len(order):
                        order_rng.shuffle(order)
                        position = 0
                    rows.append(dataset.rows[order[position]])
                    position += 1
                batch_codes = dataset.codes_many(rows)
                decoder.train()
                optimizer.zero_grad(set_to_none=True)
                ce_sum = kl_sum = event_sum = kd_sum = 0.
                event_gradient = None
                kd_gradient = None
                for begin in range(0, batch_size, micro):
                    batch = rows[begin:begin+micro]
                    ids, labels = delay_targets(batch_codes[begin:begin+micro].cuda(), SEED_FRAMES, 2048)
                    conditioning = condition(batch)
                    reference = frozen_reference(ids, conditioning)
                    if event_head is None:
                        logits = forward(ids, conditioning).logits
                    else:
                        logits, event = forward_with_event(ids, conditioning)
                        if step == 1 and begin == 0:
                            # No delayed codebook at this decoder position may see the altered suffix.
                            changed = batch_codes[begin:begin+micro].clone()
                            changed[:, :, SEED_FRAMES:] = (changed[:, :, SEED_FRAMES:] + 1) % 2048
                            changed_ids, _ = delay_targets(changed.cuda(), SEED_FRAMES, 2048)
                            assert torch.equal(ids[:, :SEED_FRAMES+1], changed_ids[:, :SEED_FRAMES+1])
                            with torch.no_grad():
                                _, check = forward_with_event(changed_ids, conditioning)
                            torch.testing.assert_close(event.detach(), check, atol=1e-6, rtol=1e-6)
                    weights = torch.stack([dataset.weights(row) for row in batch]).cuda()
                    ce, _, kl = label_weighted_loss(logits, reference, labels, weights,
                                                       per_example=args.mixed_output)
                    loss = ce + spec["kl_weight"] * kl
                    if teacher is not None:
                        mask = labels.transpose(1, 2).reshape(logits.shape[:2]) != -100
                        temperature = spec["kd_temperature"]
                        target = (teacher_logits(ids, batch)[mask].float() / temperature).softmax(-1)
                        prediction = (logits[mask].float() / temperature).log_softmax(-1)
                        kd = F.kl_div(prediction, target, reduction="batchmean") * (temperature ** 2)
                        if step == 1 and begin == 0:
                            last_adapter = next(p for name, p in reversed(list(trainable.items()))
                                                if name.endswith("lora_B"))
                            g, = torch.autograd.grad(kd, last_adapter, retain_graph=True)
                            kd_gradient = float(g.norm())
                            assert math.isfinite(kd_gradient) and kd_gradient > 0
                        loss = loss + spec["kd_weight"] * kd
                        kd_sum += float(kd.detach()) * micro / batch_size
                        del target, prediction, kd
                    if event_head is not None:
                        target = torch.stack([read_support(row) for row in batch]).cuda()
                        auxiliary = next_onset_loss(event, target)
                        if step == 1 and begin == 0:
                            last_adapter = next(p for name, p in reversed(list(trainable.items()))
                                                if name.endswith("lora_B"))
                            g, = torch.autograd.grad(auxiliary, last_adapter, retain_graph=True)
                            event_gradient = float(g.norm())
                            assert math.isfinite(event_gradient) and event_gradient > 0
                        loss = loss + args.event_weight * auxiliary
                        event_sum += float(auxiliary.detach()) * micro / batch_size
                        del event, auxiliary
                    assert torch.isfinite(loss)
                    (loss * (micro / batch_size)).backward()
                    ce_sum += float(ce.detach()) * micro / batch_size
                    kl_sum += float(kl.detach()) * micro / batch_size
                    del reference, logits, ce, kl, loss
                loudness = None
                if step == 1 or step % spec["loudness_interval"] == 0:
                    progress("sampling_loudness_crop", next_step=step)
                    item = (step // spec["loudness_interval"]) % batch_size
                    loudness = waveform_loss(rows[item], batch_codes[item:item+1].cuda(), step)
                    loudness_updates += 1
                if step == 1:
                    if args.mixed_output:
                        assert any(p.grad is not None and bool(p.grad.abs().max() > 0)
                                   for name, p in trainable.items() if name.endswith("lora_B"))
                    else:
                        assert all(decoder.lm_heads[i].weight.grad is not None and
                                   bool(decoder.lm_heads[i].weight.grad.abs().max() > 0) for i in range(8))
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                warmup = spec.get("warmup_steps", 100)
                phase = max(0., (step-warmup) / (spec["steps"]-warmup))
                rate = spec["learning_rate"] * min(1., step/warmup) * (.1 + .45 * (1+math.cos(math.pi * phase)))
                optimizer.param_groups[0]["lr"] = rate
                optimizer.step()
                update = step
                entry = dict(step=step, ce=ce_sum, kl=kl_sum, lr=rate, gradient=float(norm),
                             windows=[row["window_id"] for row in rows], loudness=loudness,
                             seconds=time.monotonic() - started_step)
                if event_head is not None:
                    entry["next_onset_nll"] = event_sum
                    if event_gradient is not None:
                        entry["next_onset_adapter_grad_norm"] = event_gradient
                if teacher is not None:
                    entry["teacher_kl"] = kd_sum
                    if kd_gradient is not None:
                        entry["teacher_kl_adapter_grad_norm"] = kd_gradient
                log.write(json.dumps(entry) + "\n")
                if step == 1 or step % 8 == 0:
                    progress("training", loudness_updates=loudness_updates, latest=entry)
                if step == 1 or step % spec["save_every"] == 0:
                    save_checkpoint(step)
                pilot = step in spec.get("pilot_validation_steps", ())
                if pilot or (step % spec["validation_every"] == 0 and step < spec["steps"]):
                    validation_result = evaluate(f"{step:04d}")
                    if pilot:
                        initial = json.loads((out / "validation-0000.json").read_text())["macro_nll"]["mix"]
                        current = validation_result["macro_nll"]["mix"]
                        progress("pilot_validation", mix_nll=current, initial_mix_nll=initial,
                                 loudness_updates=loudness_updates)
                        if current > initial + spec["max_pilot_nll_regression"]:
                            raise RuntimeError(f"Mix validation NLL increased from {initial:.3f} to {current:.3f}")

        progress("rendering_full_validation", loudness_updates=loudness_updates)
        result = evaluate(f"{spec['steps']:04d}", render=True)
        write_json(out / "result.json", dict(status="complete", optimizer_updates=update,
                                             musicgen_rl_updates=0, loudness_updates=loudness_updates,
                                             evaluation=result))
        progress("complete", loudness_updates=loudness_updates)
    except BaseException as exc:
        write_json(out / "result.json", dict(status="failed", optimizer_updates=update,
                                             musicgen_rl_updates=0, error=repr(exc)))
        raise


if __name__ == "__main__":
    main()
