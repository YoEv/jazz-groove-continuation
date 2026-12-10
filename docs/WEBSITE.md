# Listening website

Public study: https://jazz-groove-continuation-study.evevstudio.chatgpt.site/

The **Validation** page compares six Large teachers and two Small students on
eight validation compositions. Choose a track, then compare clips from the
same five-second opening. The “Play from 0:05” button starts at the continuation.
Drums-only and bass-only clips belong to the separate-output teacher.
The page shows seed-predicted, chart-derived, and detector-estimated beat grids.

The **Listening Analysis** page compares temperatures 1.00 and 0.90 at fixed weights
and sampling seed 42. Its six tunes contain three training demonstrations and
three held-out examples. Use the held-out filter for evaluation; an average over
all six is not a held-out result. Drum/onset displays are detector estimates,
and the recording's MIDI overlay includes automatically transcribed bass.

The website's “Download scores” link exports per-clip JSON. The same score
snapshots are stored in `release/results/`. The selected KD200 audio is included
in `release/generation/`; historical audio for the eight validation conditions
can be acquired with `python scripts/evaluate_validation_audio.py --download`.
The fixed model download is linked from the repository README.

This refresh does not republish or alter the website. The original buildless
website snapshot remains in the existing local research checkout under
`sites/public-groove-study/dist/`. To view that existing snapshot locally, run
`python -m http.server 8000 --directory sites/public-groove-study/dist` and open
`http://localhost:8000/`. A clean release checkout uses the public site and the
compact artifact package, rather than duplicating every historical media file.
