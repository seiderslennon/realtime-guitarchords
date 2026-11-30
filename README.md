# GuitarBot — Near-Realtime Chord Recognition (BTC)

Noise2Fret (tablature diffusion) was removed. This project uses **BTC**
([Park et al., ISMIR 2019](https://github.com/jayg996/BTC-ISMIR19)) for
**named chord** recognition from guitar audio, with a JamPilot-style sliding window.

See **[PLAN.md](PLAN.md)** for the full design.

## Layout

```
$HOME/GuitarBot/Noise2Fret/          # git: thin code
  src/                               # our wrappers
  vendor  → scratch/.../vendor       # BTC-ISMIR19 clone (+ JamPilot btc.py ref)
  weights → scratch/.../weights      # *.pt / *.npz checkpoints
  recordings → scratch/.../recordings

/storage/scratch1/3/lseiders3/GuitarBot/
  vendor/BTC-ISMIR19/
  weights/{btc_model.pt,btc_model_large_voca.pt,btc_large_voca.npz}
  recordings/
  venv/                              # optional conda/venv here
```

Override scratch root with `GUITARBOT_SCRATCH` if needed.

## Setup

```bash
# On PACE: either load a torch module, or use a scratch venv
module load pytorch/2.1.0   # or pytorch/25.10 — check `module spider pytorch`
# OR:
python3 -m venv /storage/scratch1/3/lseiders3/GuitarBot/venv
source /storage/scratch1/3/lseiders3/GuitarBot/venv/bin/activate
pip install -r requirements.txt

# Weights should already be on scratch; re-fetch if missing:
bash scripts/fetch_btc.sh
```

**Note:** `git remote origin` still points at the upstream Noise2Fret repo.
Create a new GitHub remote before pushing — do not force-push over Noise2Fret.

## Usage

```bash
cd src

# Offline sanity check (BTC ships an example under vendor)
python recognize_file.py ../vendor/BTC-ISMIR19/test/example.mp3

# Maj/min-only (often better for dry guitar)
python recognize_file.py ~/clip.wav --majmin

# Live mic (near-realtime)
python realtime.py --list-devices
python realtime.py                 # large vocabulary
python realtime.py --majmin        # stabler maj/min
```

## Status

- [x] Remove Noise2Fret
- [x] Scratch/home split + BTC clone + weights
- [x] Offline + live scaffold
- [ ] Validate on example.mp3 / your guitar recording
- [ ] Tune hop / trust-tail / debounce on real playing
