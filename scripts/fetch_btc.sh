#!/usr/bin/env bash
# Fetch / refresh BTC vendor + weights onto scratch (not home).
set -euo pipefail

SCRATCH="${GUITARBOT_SCRATCH:-/storage/scratch1/3/lseiders3/GuitarBot}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

mkdir -p "$SCRATCH"/{vendor,weights,recordings,venv}

if [[ ! -d "$SCRATCH/vendor/BTC-ISMIR19/.git" ]]; then
  echo "Cloning BTC-ISMIR19 → $SCRATCH/vendor/BTC-ISMIR19"
  git clone --depth 1 https://github.com/jayg996/BTC-ISMIR19.git "$SCRATCH/vendor/BTC-ISMIR19"
else
  echo "BTC-ISMIR19 already present"
fi

# Official PyTorch checkpoints (also live under vendor/.../test/)
for f in btc_model.pt btc_model_large_voca.pt; do
  src="$SCRATCH/vendor/BTC-ISMIR19/test/$f"
  dst="$SCRATCH/weights/$f"
  if [[ -f "$src" && ! -f "$dst" ]]; then
    cp -n "$src" "$dst"
    echo "Copied $f → weights/"
  elif [[ ! -f "$dst" ]]; then
    echo "Downloading $f from GitHub…"
    curl -fL --retry 3 -o "$dst" \
      "https://raw.githubusercontent.com/jayg996/BTC-ISMIR19/master/test/$f"
  else
    echo "Have $dst"
  fi
done

# Optional JamPilot NumPy port reference + npz
if [[ ! -f "$SCRATCH/vendor/jampilot_btc.py" ]]; then
  curl -fL -o "$SCRATCH/vendor/jampilot_btc.py" \
    "https://raw.githubusercontent.com/jweigend/JamPilot/main/jampilot/btc.py"
fi
if [[ ! -f "$SCRATCH/weights/btc_large_voca.npz" ]] || \
   [[ "$(stat -c%s "$SCRATCH/weights/btc_large_voca.npz")" -lt 10000000 ]]; then
  curl -fL --retry 3 -o "$SCRATCH/weights/btc_large_voca.npz" \
    "https://raw.githubusercontent.com/jweigend/JamPilot/main/jampilot/data/btc_large_voca.npz"
fi

# Symlinks in home repo
ln -sfn "$SCRATCH/vendor" "$REPO_ROOT/vendor"
ln -sfn "$SCRATCH/weights" "$REPO_ROOT/weights"
ln -sfn "$SCRATCH/recordings" "$REPO_ROOT/recordings"

echo "Done."
ls -lh "$SCRATCH/weights"
ls -la "$REPO_ROOT" | sed -n '1,20p'
