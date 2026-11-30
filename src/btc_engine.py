"""Thin PyTorch wrapper around official BTC-ISMIR19 for file + stream use."""
from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import yaml

from paths import BTC_DIR, weight_path

# BTC (2019) expects older NumPy / PyYAML APIs.
for _alias, _type in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _alias):
        setattr(np, _alias, _type)

if not getattr(yaml.load, "_guitarbot_patched", False):
    _yaml_load = yaml.load

    def _yaml_load_compat(stream, Loader=None):  # noqa: N803
        return _yaml_load(stream, Loader=Loader or yaml.SafeLoader)

    _yaml_load_compat._guitarbot_patched = True  # type: ignore[attr-defined]
    yaml.load = _yaml_load_compat

if str(BTC_DIR) not in sys.path:
    sys.path.insert(0, str(BTC_DIR))

from btc_model import BTC_model  # noqa: E402
from utils.hparams import HParams  # noqa: E402
from utils.mir_eval_modules import idx2chord, idx2voca_chord  # noqa: E402

warnings.filterwarnings("ignore")

SR = 22050
HOP = 2048
N_BINS = 144
BINS_PER_OCTAVE = 24
TIMESTEP = 108  # ~10 s window
FRAME_SEC = HOP / SR  # ~0.0929 s
WINDOW_SEC = TIMESTEP * FRAME_SEC


@dataclass
class ChordSegment:
    start: float
    end: float
    chord: str


class BTCEngine:
    def __init__(self, large_voca: bool = True, device: str | None = None):
        self.large_voca = large_voca
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        config_path = BTC_DIR / "run_config.yaml"
        self.config = HParams.load(str(config_path))
        if large_voca:
            self.config.feature["large_voca"] = True
            self.config.model["num_chords"] = 170
            self.idx_to_chord = idx2voca_chord()
        else:
            self.config.feature["large_voca"] = False
            self.config.model["num_chords"] = 25
            self.idx_to_chord = {i: c for i, c in enumerate(idx2chord)}

        ckpt = weight_path(large_voca=large_voca)
        if not ckpt.is_file():
            raise FileNotFoundError(
                f"Missing BTC weights at {ckpt}. "
                "Put checkpoints under scratch weights/."
            )

        self.model = BTC_model(config=self.config.model).to(self.device)
        checkpoint = torch.load(ckpt, map_location=self.device, weights_only=False)
        self.mean = checkpoint["mean"]
        self.std = checkpoint["std"]
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def waveform_to_features(self, y: np.ndarray, sr: int = SR) -> np.ndarray:
        """Return log-|CQT| with shape (n_bins, n_frames), matching BTC preprocessing."""
        import librosa

        if sr != SR:
            y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR)
        y = np.asarray(y, dtype=np.float32).reshape(-1)
        if y.size == 0:
            return np.zeros((N_BINS, 0), dtype=np.float32)

        # Chunk like upstream audio_file_to_features (10 s blocks).
        inst = int(SR * self.config.mp3["inst_len"])
        parts = []
        pos = 0
        while pos < len(y):
            chunk = y[pos : pos + inst]
            cqt = librosa.cqt(
                chunk,
                sr=SR,
                n_bins=N_BINS,
                bins_per_octave=BINS_PER_OCTAVE,
                hop_length=HOP,
            )
            parts.append(cqt)
            pos += inst
        feature = np.concatenate(parts, axis=1)
        return np.log(np.abs(feature) + 1e-6).astype(np.float32)

    @torch.no_grad()
    def predict_frame_labels(self, feature: np.ndarray) -> np.ndarray:
        """feature: (n_bins, T) → integer label per frame (length T, padded trimmed)."""
        if feature.shape[1] == 0:
            return np.zeros(0, dtype=np.int64)

        x = feature.T  # (T, bins)
        x = (x - self.mean) / self.std
        n_timestep = TIMESTEP
        orig_t = x.shape[0]
        num_pad = (n_timestep - (orig_t % n_timestep)) % n_timestep
        if num_pad:
            x = np.pad(x, ((0, num_pad), (0, 0)), mode="constant")
        num_instance = x.shape[0] // n_timestep

        labels = []
        xt = torch.tensor(x, dtype=torch.float32, device=self.device).unsqueeze(0)
        for t in range(num_instance):
            sl = xt[:, n_timestep * t : n_timestep * (t + 1), :]
            self_attn_output, _ = self.model.self_attn_layers(sl)
            # SoftmaxOutputLayer already returns class indices (B, T), not logits.
            prediction, _ = self.model.output_layer(self_attn_output)
            labels.append(prediction.squeeze(0).detach().cpu().numpy())
        out = np.concatenate(labels, axis=0)[:orig_t]
        return out.astype(np.int64)

    def labels_to_segments(
        self,
        labels: Iterable[int],
        frame_sec: float = FRAME_SEC,
        min_segment_sec: float = 0.25,
        trust_tail_sec: float | None = None,
    ) -> list[ChordSegment]:
        """Collapse frame labels → segments; drop short flicker; optional edge distrust."""
        labels = list(labels)
        if not labels:
            return []

        n = len(labels)
        if trust_tail_sec is not None:
            # Bidirectional model is unreliable at the newest edge: ignore last N seconds.
            keep = max(1, n - int(trust_tail_sec / frame_sec))
            labels = labels[:keep]

        raw: list[ChordSegment] = []
        start_i = 0
        prev = labels[0]
        for i in range(1, len(labels)):
            if labels[i] != prev:
                raw.append(
                    ChordSegment(
                        start=start_i * frame_sec,
                        end=i * frame_sec,
                        chord=self.idx_to_chord[int(prev)],
                    )
                )
                start_i = i
                prev = labels[i]
        raw.append(
            ChordSegment(
                start=start_i * frame_sec,
                end=len(labels) * frame_sec,
                chord=self.idx_to_chord[int(prev)],
            )
        )

        # Merge segments shorter than min_segment_sec into the previous chord.
        merged: list[ChordSegment] = []
        for seg in raw:
            if merged and (seg.end - seg.start) < min_segment_sec:
                merged[-1] = ChordSegment(
                    merged[-1].start, seg.end, merged[-1].chord
                )
            elif merged and seg.chord == merged[-1].chord:
                merged[-1] = ChordSegment(merged[-1].start, seg.end, seg.chord)
            else:
                merged.append(seg)
        return merged

    def recognize_audio(
        self,
        y: np.ndarray,
        sr: int = SR,
        min_segment_sec: float = 0.25,
        trust_tail_sec: float | None = None,
    ) -> list[ChordSegment]:
        feat = self.waveform_to_features(y, sr=sr)
        labels = self.predict_frame_labels(feat)
        return self.labels_to_segments(
            labels,
            min_segment_sec=min_segment_sec,
            trust_tail_sec=trust_tail_sec,
        )

    def recognize_file(self, path: str | Path, **kwargs) -> list[ChordSegment]:
        import librosa

        y, sr = librosa.load(str(path), sr=SR, mono=True)
        return self.recognize_audio(y, sr=sr, **kwargs)
