"""StarVector image-to-SVG inference.

Usage:
    python run_im2svg.py <input_image> [--model 1b|8b] [--max-length 4000]

Writes:
    outputs/starvector/<input_stem>.svg
    outputs/starvector/<input_stem>.preview.png  (rasterized SVG, for visual diff)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _load_dotenv() -> None:
    env_file = Path(__file__).resolve().parents[2] / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

import torch
from PIL import Image
from transformers import AutoModelForCausalLM

from starvector.data.util import process_and_rasterize_svg

MODELS = {
    "1b": "starvector/starvector-1b-im2svg",
    "8b": "starvector/starvector-8b-im2svg",
}

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "starvector"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", choices=MODELS.keys(), default="1b")
    ap.add_argument("--max-length", type=int, default=4000)
    args = ap.parse_args()

    if not args.image.exists():
        print(f"input not found: {args.image}", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_name = MODELS[args.model]

    print(f"loading {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, trust_remote_code=True
    )
    processor = model.model.processor
    model.cuda().eval()

    print(f"reading {args.image}")
    image_pil = Image.open(args.image).convert("RGB")
    pixel_values = processor(image_pil, return_tensors="pt")["pixel_values"].cuda()
    # Processor returns [3, H, W] (no batch). Image encoder expects [B, 3, H, W].
    # Upstream quickstart's `squeeze` is a known bug — unsqueeze instead.
    if pixel_values.dim() == 3:
        pixel_values = pixel_values.unsqueeze(0)

    print(f"generating (max_length={args.max_length})")
    with torch.inference_mode():
        raw_svg = model.generate_im2svg(
            {"image": pixel_values}, max_length=args.max_length
        )[0]
    svg, raster_image = process_and_rasterize_svg(raw_svg)

    stem = args.image.stem
    svg_path = OUTPUT_DIR / f"{stem}.{args.model}.svg"
    preview_path = OUTPUT_DIR / f"{stem}.{args.model}.preview.png"
    svg_path.write_text(svg)
    raster_image.save(preview_path)

    print(f"wrote {svg_path}")
    print(f"wrote {preview_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
