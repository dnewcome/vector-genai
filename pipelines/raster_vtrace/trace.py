"""VTracer image-to-SVG (no ML — classical raster→vector tracing).

Useful as a baseline against StarVector / OmniSVG. VTracer is geometry-only;
it has no semantic understanding but produces clean, deterministic output.

Usage:
    python trace.py <input_image> [--mode color|binary] [--filter-speckle 4]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import vtracer

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "raster_vtrace"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--mode", choices=["color", "binary"], default="color")
    ap.add_argument("--filter-speckle", type=int, default=4,
                    help="Discard speckles smaller than this many px (default 4)")
    ap.add_argument("--color-precision", type=int, default=6,
                    help="Bits of color precision; lower = more flat (default 6)")
    ap.add_argument("--corner-threshold", type=int, default=60,
                    help="Min angle (deg) to consider a corner (default 60)")
    args = ap.parse_args()

    if not args.image.exists():
        print(f"input not found: {args.image}", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_svg = OUTPUT_DIR / f"{args.image.stem}.vtrace.svg"

    vtracer.convert_image_to_svg_py(
        str(args.image),
        str(out_svg),
        colormode=args.mode,
        filter_speckle=args.filter_speckle,
        color_precision=args.color_precision,
        corner_threshold=args.corner_threshold,
    )
    print(f"wrote {out_svg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
