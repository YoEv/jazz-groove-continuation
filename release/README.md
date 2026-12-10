# Compact experiment release

One validation input set, selected KD200 generation examples, and scores for
all eight ablation conditions. There are no model checkpoints here.

- `validation/`: eight five-second recorded inputs; eight listening IDs and 24
  fixed NLL IDs. It is not the complete 5,991-window validation corpus.
- `generation/`: eight validation clips and twelve additional clips (six tunes,
  temperatures 1.00/0.90). Files include the recorded opening plus continuation.
- `manifest.json`: per-file hashes, duration, split, model, and source URL.
- `results/`: original per-clip measurements and historical audio download hashes.
- `JazzSAMBA-NOTICE.txt`: retain with redistributed source excerpts.

Run `python scripts/verify_release.py` and `python scripts/summarize_results.py`
from the repository root. Dataset source: JazzSAMBA, Phillip Long and contributors.
Generated examples derive from MusicGen; retain the upstream CC BY-NC 4.0 terms.
The extra examples include training compositions and must not all be treated as
held-out evaluation. Metadata records each source split.
