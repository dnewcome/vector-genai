"""Image -> SVG via any vision-capable OpenRouter model.

Usage:
    python im2svg.py ../../samples/sample-0.png
    python im2svg.py ../../samples/sample-0.png --model openai/gpt-4o
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

from _common import (
    OUTPUT_DIR,
    SYSTEM_PROMPT,
    call_openrouter,
    extract_svg,
    load_dotenv,
)

load_dotenv()

MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def encode_image(path: Path) -> str:
    mime = MIME_BY_EXT.get(path.suffix.lower(), "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.6")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--instruction", default=(
        "Generate SVG code that accurately represents this image. "
        "Capture the main shapes, colors, and composition."
    ))
    args = ap.parse_args()

    if not args.image.exists():
        print(f"input not found: {args.image}", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_url = encode_image(args.image)
    print(f"requesting {args.model} on {args.image.name}")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": args.instruction},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    raw = call_openrouter(args.model, messages, max_tokens=args.max_tokens)
    svg = extract_svg(raw)

    model_slug = args.model.replace("/", "_")
    out = OUTPUT_DIR / f"{args.image.stem}.{model_slug}.svg"
    out.write_text(svg)
    print(f"wrote {out} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
