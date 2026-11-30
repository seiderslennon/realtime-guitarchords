#!/usr/bin/env python3
"""Offline WAV/MP3 → chord timeline (sanity check for BTC weights)."""
from __future__ import annotations

import argparse
from pathlib import Path

from btc_engine import BTCEngine


def main() -> None:
    p = argparse.ArgumentParser(description="Recognize chords in an audio file with BTC")
    p.add_argument("audio", type=Path, help="WAV or MP3 path")
    p.add_argument(
        "--majmin",
        action="store_true",
        help="Use 25-class maj/min model instead of large vocabulary",
    )
    p.add_argument("--lab", type=Path, default=None, help="Optional .lab output path")
    args = p.parse_args()

    engine = BTCEngine(large_voca=not args.majmin)
    segs = engine.recognize_file(args.audio)
    for s in segs:
        print(f"{s.start:7.3f}  {s.end:7.3f}  {s.chord}")

    if args.lab:
        args.lab.parent.mkdir(parents=True, exist_ok=True)
        with args.lab.open("w") as f:
            for s in segs:
                f.write(f"{s.start:.3f} {s.end:.3f} {s.chord}\n")
        print(f"wrote {args.lab}")


if __name__ == "__main__":
    main()
