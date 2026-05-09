"""Text -> SVG via any OpenRouter chat model.

Usage:
    python text2svg.py "a flat icon of a fox"
    python text2svg.py "..." --model openai/gpt-4o
    python text2svg.py "..." --model anthropic/claude-opus-4.7
"""
from __future__ import annotations

import argparse
import re
import sys

from _common import (
    OUTPUT_DIR,
    SYSTEM_PROMPT,
    call_openrouter,
    extract_svg,
    load_dotenv,
)

load_dotenv()


def slugify(s: str, max_len: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:max_len] or "image"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model", default="anthropic/claude-sonnet-4.6")
    ap.add_argument("--max-tokens", type=int, default=8000)
    args = ap.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"requesting {args.model}: {args.prompt!r}")
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Generate an SVG illustration for: {args.prompt}"},
    ]
    raw = call_openrouter(args.model, messages, max_tokens=args.max_tokens)
    svg = extract_svg(raw)

    model_slug = args.model.replace("/", "_")
    stem = slugify(args.prompt)
    out = OUTPUT_DIR / f"{stem}.{model_slug}.svg"
    out.write_text(svg)
    print(f"wrote {out} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
