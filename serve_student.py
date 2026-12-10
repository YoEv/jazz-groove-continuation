"""Run the jazz student locally and serve WAV continuation requests from Max."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import math
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from training.codec_policy_rollout import sample_codes

DEFAULT_MODEL = "Dev4IC/jazz-groove-small-kd200"
DEFAULT_REVISION = "3a706457348d21e1ba11adf2b8143f63d2162eb0"
CAPTION = "Instrumental bebop jazz rhythm section, acoustic double bass and jazz drum kit only. No vocals."
RATE = 32000
SEED_SAMPLES = 5 * RATE
OUTPUT_SAMPLES = 10 * RATE
MAX_BODY = 8 * 1024 * 1024


def read_seed(content):
    with sf.SoundFile(io.BytesIO(content)) as audio:
        if audio.format not in {"WAV", "WAVEX"} or audio.channels not in (1, 2):
            raise ValueError("Send a mono or stereo WAV")
        if not 8000 <= audio.samplerate <= 192000 or audio.frames != 5 * audio.samplerate:
            raise ValueError("WAV must be exactly five seconds at 8–192 kHz")
        rate = audio.samplerate
        samples = audio.read(dtype="float32", always_2d=True).mean(axis=1)
    if not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("WAV must contain finite, non-silent audio")
    if rate != RATE:
        gcd = math.gcd(rate, RATE)
        samples = resample_poly(samples, RATE // gcd, rate // gcd).astype("float32")
    if samples.shape != (SEED_SAMPLES,):
        raise ValueError("Resampling did not produce a five-second seed")
    return samples


class Student:
    def __init__(self, source, revision, device, temperature=1.0):
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        self.temperature = temperature
        self.device = torch.device(device)
        dtype = torch.float16 if device == "mps" else torch.bfloat16
        self.codec_device = torch.device("cpu") if device == "mps" else self.device
        self.encode_dtype = torch.float32 if device == "mps" else dtype
        opts = {"revision": revision} if revision else {}
        processor = AutoProcessor.from_pretrained(source, **opts)
        self.model = MusicgenForConditionalGeneration.from_pretrained(
            source, dtype=dtype, attn_implementation="eager", **opts
        ).to(self.device).eval()
        if self.model.decoder.config.num_codebooks != 4 or self.model.audio_encoder.config.sampling_rate != RATE:
            raise ValueError("Expected a mono MusicGen model with four codebooks at 32 kHz")
        self.model.audio_encoder.to(device=self.codec_device, dtype=self.encode_dtype)
        text = processor(text=[CAPTION], return_tensors="pt").to(self.device)
        self.mask = text.attention_mask
        with torch.inference_mode():
            hidden = self.model.text_encoder(**text).last_hidden_state
            self.condition = self.model.enc_to_dec_proj(hidden)

    @torch.inference_mode()
    def generate(self, samples, seed):
        wave = torch.from_numpy(samples)[None, None].to(device=self.codec_device, dtype=self.encode_dtype)
        codec = self.model.audio_encoder
        codec.to(dtype=self.encode_dtype)
        encoded = codec.encode(wave)
        codes = encoded.audio_codes[0].to(device=self.device, dtype=torch.long)
        if codes.shape != (1, 4, 250):
            raise RuntimeError(f"Unexpected code shape: {tuple(codes.shape)}")

        def forward(ids, past, use_cache):
            result = self.model.decoder(input_ids=ids, encoder_hidden_states=self.condition,
                                      encoder_attention_mask=self.mask, past_key_values=past,
                                      use_cache=use_cache)
            result.logits = result.logits / self.temperature
            return result

        generator = torch.Generator(device=self.device).manual_seed(seed)
        sampled = sample_codes(forward, codes, 500, 2048, generator)
        codec.float()
        decoded = codec.decode(sampled["codes"][None].to(self.codec_device), audio_scales=encoded.audio_scales).audio_values
        output = decoded[0, 0, SEED_SAMPLES:SEED_SAMPLES + OUTPUT_SAMPLES].float().cpu().numpy()
        if output.shape != (OUTPUT_SAMPLES,) or not np.isfinite(output).all():
            raise RuntimeError("Invalid generated audio")
        wav = io.BytesIO()
        sf.write(wav, output, RATE, format="WAV", subtype="PCM_16")
        return wav.getvalue()


def make_handler(student, source):
    busy = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, code, data, mime="application/json", headers=None):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(data)

        def message(self, code, **fields):
            self.respond(code, json.dumps(fields).encode("utf-8"))

        def do_GET(self):
            if urlsplit(self.path).path != "/health":
                return self.message(404, error="unknown_route")
            self.message(200, ready=True, busy=busy.locked(), model=source,
                         sample_rate=RATE, seed_seconds=5, output_seconds=10,
                         temperature=student.temperature)

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/generate":
                return self.message(404, error="unknown_route")
            if self.headers.get_content_type() not in {"audio/wav", "audio/x-wav"}:
                return self.message(415, error="expected_audio_wav")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                seed = int(parse_qs(url.query).get("seed", ["42"])[0])
                if not 0 <= seed < 2**63:
                    raise ValueError("seed out of range")
            except ValueError:
                return self.message(400, error="invalid_length_or_seed")
            if not 0 < size <= MAX_BODY:
                return self.message(413, error="invalid_body_size")
            if not busy.acquire(blocking=False):
                return self.message(503, error="busy")
            try:
                try:
                    audio = read_seed(self.rfile.read(size))
                except (ValueError, RuntimeError) as error:
                    return self.message(422, error=str(error))
                tick = time.monotonic()
                output = student.generate(audio, seed)
                self.respond(200, output, "audio/wav",
                             {"X-Generation-Seconds": f"{time.monotonic() - tick:.3f}"})
            except (BrokenPipeError, ConnectionResetError):
                logging.info("Client closed request")
            except Exception:
                logging.exception("Inference failed")
                self.message(500, error="generation_failed")
            finally:
                busy.release()

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--revision")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    revision = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else None)
    model = Student(args.model, revision, args.device, args.temperature)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(model, args.model)) as server:
        print(f"Ready on http://127.0.0.1:{args.port} ({args.device})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
