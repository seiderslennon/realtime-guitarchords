#!/usr/bin/env python3
"""Near-realtime mic chord recognition (JamPilot-style sliding BTC window)."""
from __future__ import annotations

import argparse
import collections
import sys
import time

import numpy as np

from btc_engine import BTCEngine, SR, WINDOW_SEC


def main() -> None:
    p = argparse.ArgumentParser(description="Live mic → BTC chords")
    p.add_argument("--hop-ms", type=float, default=250.0, help="Analysis hop (ms)")
    p.add_argument(
        "--trust-tail",
        type=float,
        default=1.5,
        help="Seconds at newest edge to distrust (bidirectional)",
    )
    p.add_argument(
        "--majmin",
        action="store_true",
        help="Use 25-class maj/min model (often stabler on dry guitar)",
    )
    p.add_argument("--device", type=int, default=None, help="sounddevice input index")
    p.add_argument("--list-devices", action="store_true")
    args = p.parse_args()

    try:
        import sounddevice as sd
    except ImportError:
        print("Install sounddevice: pip install sounddevice", file=sys.stderr)
        sys.exit(1)

    if args.list_devices:
        print(sd.query_devices())
        return

    print("Loading BTC…", flush=True)
    engine = BTCEngine(large_voca=not args.majmin)
    hop_s = args.hop_ms / 1000.0
    buf_secs = WINDOW_SEC + 2.0
    maxlen = int(buf_secs * SR)
    ring = collections.deque(maxlen=maxlen)
    last_printed = None

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        if status:
            print(status, file=sys.stderr)
        mono = indata[:, 0].copy()
        ring.extend(mono.tolist())

    print(
        f"Listening @ {SR} Hz | window={WINDOW_SEC:.1f}s hop={args.hop_ms:.0f}ms "
        f"| distrust last {args.trust_tail:.1f}s | Ctrl+C to stop",
        flush=True,
    )
    with sd.InputStream(
        samplerate=SR,
        channels=1,
        dtype="float32",
        blocksize=int(SR * 0.05),
        device=args.device,
        callback=callback,
    ):
        try:
            while True:
                time.sleep(hop_s)
                if len(ring) < int(SR * 2.0):
                    continue
                y = np.fromiter(ring, dtype=np.float32)
                # Use trailing WINDOW_SEC (+ a little) for CQT.
                n = int(WINDOW_SEC * SR)
                if y.size > n:
                    y = y[-n:]
                segs = engine.recognize_audio(
                    y, sr=SR, trust_tail_sec=args.trust_tail, min_segment_sec=0.25
                )
                if not segs:
                    continue
                # Current stable chord = last segment after edge distrust.
                chord = segs[-1].chord
                if chord in ("N", "X"):
                    continue
                if chord != last_printed:
                    ts = time.strftime("%H:%M:%S")
                    print(f"[{ts}] {chord}", flush=True)
                    last_printed = chord
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
