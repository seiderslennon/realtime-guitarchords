# GuitarBot Chord Recognition — Plan

Replace Noise2Fret (audio→tablature diffusion) with **near-realtime guitar chord recognition** using BTC (Park et al., ISMIR 2019), wrapped in a JamPilot-style sliding window.

## Storage layout (PACE)

| What | Where | Why |
|------|--------|-----|
| Thin app code (git) | `$HOME/GuitarBot/Noise2Fret/` | Small, versioned |
| BTC vendor clone | `/storage/scratch1/3/lseiders3/GuitarBot/vendor/BTC-ISMIR19/` | Upstream repo + its utils |
| Checkpoints | `/storage/scratch1/3/lseiders3/GuitarBot/weights/` | ~36 MB+ models |
| Recordings / venv | scratch `recordings/`, `venv/` | Bulky / machine-local |
| Symlinks in home repo | `vendor` → scratch, `weights` → scratch, `recordings` → scratch | Code sees stable relative paths |

Home quota stays light; scratch holds artifacts.

## Pipeline (near-realtime)

```
mic (sounddevice)
  → ring buffer (~10–15 s @ 22.05 kHz)
  → every ~250 ms: take last 10 s
  → CQT (144 bins, 24/oct, hop 2048)  [same as BTC training]
  → normalize with checkpoint mean/std
  → BTC forward (108-frame window)
  → frame → chord labels
  → distrust window edge (bidirectional model)
  → debounce (<250 ms segments merged)
  → print / append progression when chord changes
```

## Phases

1. **Done:** strip Noise2Fret; fetch BTC + weights onto scratch; symlink layout.
2. **Next:** offline WAV → chord `.lab` CLI (sanity check against BTC `test/example.mp3`).
3. **Then:** mic ring-buffer loop with edge distrust + debounce.
4. **Later (optional):** onset refine, maj/min-only vocab for stabler guitar, progression export JSON/MIDI.

## Model choice

- Default: **`btc_model_large_voca.pt`** (170 classes: maj/min/7/sus/…).
- Fallback: **`btc_model.pt`** (25 maj/min) if large vocab flickers on dry guitar.
- JamPilot NumPy port (`vendor/jampilot_btc.py` + `btc_large_voca.npz`) kept as reference; primary path uses official PyTorch BTC for fidelity to upstream.

## Non-goals (for now)

- System-audio delay / Spotify jam lead (JamPilot specialty).
- String–fret tablature (Noise2Fret).
- Beat snapping / guitar-voicing diagrams.

## Caveats

- BTC trained on pop mixes → solo acoustic guitar is out-of-domain; expect good maj/min, weaker exotic qualities.
- Bidirectional → not sample-true realtime; expect ~0.5–2 s stable lag after a change.
- Upstream weights: research use; do not republish checkpoints casually.
