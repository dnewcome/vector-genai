"""Shared helpers for OpenRouter-based SVG pipelines."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs" / "llm_api"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = (
    "You are an expert SVG code generator. "
    "Output ONLY a single valid SVG document — no prose, no markdown fences, no commentary. "
    "Start with <svg ...> and end with </svg>. "
    "Use a viewBox. Prefer <path> elements. Keep total size reasonable (under 200 paths)."
)


def load_dotenv() -> None:
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def get_api_key() -> str:
    key = os.environ.get("OPENROUTER_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("error: OPENROUTER_KEY not set in environment or .env", file=sys.stderr)
        sys.exit(2)
    return key


def call_openrouter(model: str, messages: list, max_tokens: int = 8000) -> str:
    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/local/vector-genai",
        "X-Title": "vector-genai",
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3,
    }
    resp = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=300)
    if resp.status_code != 200:
        print(f"openrouter error {resp.status_code}: {resp.text[:500]}", file=sys.stderr)
        sys.exit(1)
    data = resp.json()
    return data["choices"][0]["message"]["content"]


_SVG_RE = re.compile(r"<svg[\s\S]*?</svg>", re.IGNORECASE)


def extract_svg(text: str) -> str:
    m = _SVG_RE.search(text)
    if not m:
        print("error: no <svg>...</svg> block found in response. Full response:",
              file=sys.stderr)
        print(text, file=sys.stderr)
        sys.exit(1)
    return m.group(0)
