# Jazz Groove Student for interface developers

The model accepts **five seconds of a recorded drum and bass mix** and generates **ten seconds of mono accompaniment**. The HTTP response contains the continuation alone.

- [Download the step-200 distilled MusicGen Small model](https://huggingface.co/Dev4IC/jazz-groove-small-kd200)
- The release matches **Continued training + distillation · 200 steps** from the public listening study. The complete FP16 export is 1.18 GB and includes the 419.6M-parameter decoder, codec, and text encoder.
- The weights are licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the model card for [Meta MusicGen](https://huggingface.co/facebook/musicgen-small) and [JazzSAMBA](https://zenodo.org/records/22943963) attribution.

## Start the service

From the project root, use Python 3.11 or 3.12. For GPU inference, install the PyTorch build for the target CUDA environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "torch>=2.11" "transformers==4.57.6" huggingface_hub safetensors sentencepiece numpy scipy soundfile
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.40 \
python serve_student.py --device mps --port 8765 \
  --model Dev4IC/jazz-groove-small-kd200 --revision 3a706457348d21e1ba11adf2b8143f63d2162eb0
```

Use `--device cuda` on NVIDIA or `--device cpu` for a CPU smoke test. On Apple Silicon, the transformer uses MPS and the audio codec uses CPU FP32. The allocator settings bound Metal memory use. The first launch downloads and loads the model. For an existing download, pass `--model /path/to/unpacked/model`.

Use a loopback service on the same machine as Max. If the model runs on a different computer, forward the service port over the team's existing authenticated SSH connection, for example `ssh -N -L 8765:127.0.0.1:8765 your-gpu-host`. The service binds to loopback and expects a single local client.

## Selected release

The service now defaults to the pinned KD200 model above. The final experiment
and all eight ablation conditions are described in [the README](README.md).
Use `--temperature 1.0` for the validation setting or `--temperature 0.9` for
the Live sampling setting. The seed remains fixed by the request parameter.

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

The earlier KD640 loopback test on Beluga CPU returned exactly 320,000 mono samples at 32 kHz in 42.5 seconds. Ableton capture, transport alignment, and playback in the actual device still need testing.

On a 16 GB Apple M4, the new MPS loopback service produced ten seconds of WAV in 14.0 seconds after warm-up. KD640 took 15.1 seconds using the same input, sampling seed, and MPS generation path. On Beluga's RTX 3060, the new model and its Large teacher took 6.7 and 12.9 seconds respectively. Each number averages two warm runs with the same five-second Blue Skies input. M3 Pro and concurrent Ableton playback were not measured.
