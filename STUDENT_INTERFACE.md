# Jazz Groove Student for interface developers

The model accepts **five seconds of a recorded drum and bass mix** and generates **ten seconds of mono accompaniment**. The HTTP response contains the continuation alone.

- [Download the public Hugging Face model](https://huggingface.co/Dev4IC/jazz-groove-student-kd640)
- Selected checkpoint: KD640, a six-layer decoder with 436.3M parameters. The complete model has 604.4M parameters and a 1.21 GB BF16 SafeTensors file. It includes the codec and text encoder.
- Model weights are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the model card for [Meta MusicGen](https://huggingface.co/facebook/musicgen-large) and [JazzSAMBA](https://zenodo.org/records/22943963) attribution.
- Expect about 6.5 seconds for warm sampling and decode on the training RTX 4090, before WAV transfer and interface overhead. Measure the actual target machine before choosing a playback buffer.

## Start the service

From the project root, use Python 3.11 or 3.12. For GPU inference, install the PyTorch build for the target CUDA environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.6" "transformers==4.57.6" huggingface_hub safetensors sentencepiece numpy scipy soundfile
python serve_student.py --device cuda --port 8765
```

Use `--device cpu` for a slower smoke test. The first launch downloads and loads the model. The default model is pinned to commit `648af9a1961bcec4c12977d9bd3533cecac4dd9e`. To override it, pass `--revision`. For an existing download, pass `--model /path/to/unpacked/model`.

Use a loopback service on the same machine as Max. If the model runs on a different computer, forward the service port over the team's existing authenticated SSH connection, for example `ssh -N -L 8765:127.0.0.1:8765 your-gpu-host`. The service binds to loopback and expects a single local client.

## Expanded student checkpoint

The independently verified KD004 release uses the selected step 3072 checkpoint.
It processed 6,144 new training windows across 60 compositions, excluding all
1,408 windows from the earlier student runs. On 24 fixed validation windows,
its composition-average NLL improved from 4.043 to 3.805, with improvements on
all eight compositions. Blue Skies improved from 4.602 to 4.313.

The complete, verified model package is on Beluga at:

```text
/home/evev/jazz-groove-pilot-20261203/artifacts/hf-jazz-groove-student-kd004-001
```

With authorized Beluga access, start the service on the same machine as that
folder:

```bash
cd /home/evev/jazz-groove-pilot-20261203
envs/policy-cpu-4576/bin/python serve_student.py \
  --model artifacts/hf-jazz-groove-student-kd004-001 --device cpu --port 8765
```

From the Live machine, forward the loopback port as described above and keep
the same existing `GET /health` and `POST /generate` requests. For an approved
copy on a separate CUDA machine, pass its package directory:

```bash
python serve_student.py --model /path/to/jazz-groove-student-kd004 --device cuda --port 8765
```

The handoff contains a 1.21 GB SafeTensors checkpoint plus model configuration
and tokenizer files. Verify `model.safetensors` against SHA-256
`9277e005f753ca5e6a20c0a0c21566d6b763006233a5bf56591f94acede0d23c`.
A loopback WAV request using the Blue Skies seed returned 320,000 finite mono
samples at 32 kHz on Beluga CPU in 43.9 seconds. With the model already loaded,
the RTX 4090 generated and decoded the three 10-second examples in 6.4–6.7
seconds each. The API requires the complete five-second input before generation.

[Matched audio comparison](https://jazz-groove-student-listening.evevstudio.chatgpt.site/compare/).
[Validation audit](artifacts/review-metadata/musicgen-student-kd-004/independent-audit.json).
[WAV API smoke result](artifacts/review-metadata/musicgen-student-kd-004/interface-smoke.json).

## WAV contract

```bash
curl --fail-with-body http://127.0.0.1:8765/health
curl --fail-with-body --max-time 120 \
  -H 'Content-Type: audio/wav' \
  --data-binary @seed.wav \
  'http://127.0.0.1:8765/generate?seed=42' \
  --output continuation.wav
```

| Item | Contract |
|---|---|
| Input | Raw WAV body, exactly 5 seconds, mono or stereo, 8–192 kHz, maximum 8 MiB. Stereo is averaged and audio is resampled to 32 kHz. |
| Output | `200 audio/wav`, PCM16, mono, 32,000 Hz, 320,000 samples. `X-Generation-Seconds` gives the service's inference time. |
| Readiness | `GET /health` returns `ready`, `busy`, timing dimensions, model source, and sample rate. |
| Errors | JSON. Linux/Max clients should handle `422` for invalid audio, `503` while another generation is active, and `500` for inference failure. |
| Randomness | Optional integer query parameter `seed` defaults to 42. Keep it fixed for an interface smoke test. |

## Max for Live

Use [`node.script`](https://docs.cycling74.com/reference/node.script) to make the request asynchronously. Record five seconds of the mixed drum-and-bass audio into a buffer, write a WAV, send it to the service, and load the returned WAV into a separate playback buffer. Check readiness before the recording begins. Start playing the continuation after it arrives, at the intended musical boundary. If the interface needs uninterrupted playback, keep a backing loop or buffered accompaniment available during generation.

The sketch below uses Node's built-in HTTP and file modules. Save it as `student_bridge.js`, load it with `node.script student_bridge.js @autostart 1`, and send it `generate <seed-path> <continuation-path>`. Route `ready <continuation-path>` to the patcher's playback-buffer load message and display `error` in the device UI.

```javascript
const max = require("max-api");
const http = require("node:http");
const fs = require("node:fs/promises");

max.addHandler("generate", async (inputPath, outputPath) => {
  try {
    const input = await fs.readFile(inputPath);
    const wav = await new Promise((resolve, reject) => {
      const req = http.request("http://127.0.0.1:8765/generate?seed=42", {
        method: "POST",
        headers: { "Content-Type": "audio/wav", "Content-Length": input.length },
      }, (res) => {
        const chunks = [];
        res.on("data", (data) => chunks.push(data));
        res.on("error", reject);
        res.on("end", () => {
          if (res.statusCode !== 200 || res.headers["content-type"] !== "audio/wav") {
            reject(new Error(`Inference returned ${res.statusCode}`));
          } else {
            resolve(Buffer.concat(chunks));
          }
        });
      });
      req.setTimeout(120000, () => req.destroy(new Error("Inference timed out")));
      req.on("error", reject);
      req.end(input);
    });
    await fs.writeFile(outputPath, wav);
    max.outlet("ready", outputPath);
  } catch (error) {
    max.outlet("error", error.message);
  }
});
```

A loopback HTTP request on Beluga CPU successfully returned exactly 320,000 mono samples at 32 kHz in 42.5 seconds. Ableton capture, transport alignment, and playback in the actual device still need testing.
