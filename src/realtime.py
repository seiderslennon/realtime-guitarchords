#!/usr/bin/env python3
"""Near-realtime mic chord recognition (JamPilot-style sliding BTC window)."""
from __future__ import annotations

import argparse
import collections
import sys
import time

import numpy as np

from btc_engine import BTCEngine, SR, WINDOW_SEC


def _device_label(sd, device: int | None) -> str:
    idx = sd.default.device[0] if device is None else device
    info = sd.query_devices(idx)
    return f"{idx}: {info['name']}"


def check_mic(sd, device: int | None, seconds: float = 8.0) -> None:
    """Live RMS meter — no BTC. Speak/play; bar should move."""
    peak_box = [0.0]

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        if status:
            print(f"\n{status}", file=sys.stderr, flush=True)
        mono = indata[:, 0]
        peak_box[0] = float(np.sqrt(np.mean(mono * mono)))

    print(f"Mic check on {_device_label(sd, device)} @ {SR} Hz", flush=True)
    print("Play/speak into the mic — bar should move. Ctrl+C to stop.\n", flush=True)

    with sd.InputStream(
        samplerate=SR,
        channels=1,
        dtype="float32",
        blocksize=int(SR * 0.05),
        device=device,
        callback=callback,
    ):
        try:
            t0 = time.time()
            max_rms = 0.0
            while time.time() - t0 < seconds:
                rms = peak_box[0]
                max_rms = max(max_rms, rms)
                # ~0.05 is moderately loud speech into a laptop mic
                width = 40
                filled = min(width, int(rms / 0.05 * width))
                bar = "#" * filled + "-" * (width - filled)
                print(f"\r  [{bar}] rms={rms:.4f}  peak={max_rms:.4f}   ", end="", flush=True)
                time.sleep(0.05)
            print()
            if max_rms < 0.001:
                print(
                    "No usable signal (rms stayed ~0).\n"
                    "On macOS this usually means Microphone permission is off for the app\n"
                    "hosting this terminal (often Cursor, Terminal, or iTerm):\n"
                    "  System Settings → Privacy & Security → Microphone → enable the app,\n"
                    "  then fully quit & reopen it and re-run --check-mic.\n"
                    "Also confirm System Settings → Sound → Input level moves when you speak.",
                    file=sys.stderr,
                )
            else:
                print(f"OK — heard audio (peak rms={max_rms:.4f}).")

        except KeyboardInterrupt:
            print("\nStopped.")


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
    p.add_argument(
        "--check-mic",
        action="store_true",
        help="Level meter only (no model) to verify the input device",
    )
    p.add_argument(
        "--check-seconds",
        type=float,
        default=8.0,
        help="Duration for --check-mic (default 8)",
    )
    args = p.parse_args()

    try:
        import sounddevice as sd
    except ImportError:
        print("Install sounddevice: pip install sounddevice", file=sys.stderr)
        sys.exit(1)

    if args.list_devices:
        print(sd.query_devices())
        return

    if args.check_mic:
        check_mic(sd, args.device, seconds=args.check_seconds)
        return

    print("Loading BTC…", flush=True)
    engine = BTCEngine(large_voca=not args.majmin)
    hop_s = args.hop_ms / 1000.0
    buf_secs = WINDOW_SEC + 2.0
    maxlen = int(buf_secs * SR)
    ring = collections.deque(maxlen=maxlen)
    last_printed = None
    last_warn = 0.0

    def callback(indata, frames, time_info, status):  # noqa: ARG001
        if status:
            print(status, file=sys.stderr)
        mono = indata[:, 0].copy()
        ring.extend(mono.tolist())

    print(
        f"Listening on {_device_label(sd, args.device)} @ {SR} Hz | "
        f"window={WINDOW_SEC:.1f}s hop={args.hop_ms:.0f}ms "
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
                rms = float(np.sqrt(np.mean(y * y)))
                now = time.time()
                if rms < 0.001 and now - last_warn > 5.0:
                    print(
                        "[warn] input near silence — try --check-mic or another --device",
                        flush=True,
                    )
                    last_warn = now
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
