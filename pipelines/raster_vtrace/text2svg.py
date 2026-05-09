"""Text → raster (SDXL Turbo) → SVG (VTracer) pipeline.

Single-step diffusion for fast iteration. Defaults tuned for clean,
flat-color illustrations that trace well.

Usage:
    python text2svg.py "a flat icon of a fox, geometric, no shading"
    python text2svg.py "..." --steps 4 --guidance 0.0 --seed 42
"""
from __future__ import annotations

import argparse
import os
import re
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
import vtracer
from diffusers import AutoPipelineForText2Image

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "raster_vtrace"

MODEL_ID = "stabilityai/sdxl-turbo"


def slugify(s: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:max_len] or "image"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--steps", type=int, default=1, help="SDXL-Turbo wants 1-4 steps")
    ap.add_argument("--guidance", type=float, default=0.0, help="SDXL-Turbo: 0.0")
    ap.add_argument("--size", type=int, default=512, help="SDXL-Turbo native is 512")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--filter-speckle", type=int, default=4)
    ap.add_argument("--color-precision", type=int, default=5)
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"loading {MODEL_ID}")
    pipe = AutoPipelineForText2Image.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16"
    ).to("cuda")

    generator = torch.Generator("cuda").manual_seed(args.seed) if args.seed is not None else None
    print(f"generating: {args.prompt!r}")
    image = pipe(
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        height=args.size,
        width=args.size,
        generator=generator,
    ).images[0]

    stem = slugify(args.prompt)
    raster_path = OUTPUT_DIR / f"{stem}.png"
    svg_path = OUTPUT_DIR / f"{stem}.svg"

    image.save(raster_path)
    print(f"wrote {raster_path}")

    vtracer.convert_image_to_svg_py(
        str(raster_path),
        str(svg_path),
        colormode="color",
        filter_speckle=args.filter_speckle,
        color_precision=args.color_precision,
    )
    print(f"wrote {svg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
