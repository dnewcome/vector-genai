# llm_api pipeline

Frontier general-purpose LLMs (via OpenRouter) generating SVG directly from text or
images. Not SVG-specialized — outputs are usually verbose vs. StarVector — but
useful as a third comparison point and works without any local GPU.

## Setup

```bash
uv venv --python 3.12 .venv
.venv/bin/uv pip install requests pillow
```

Set `OPENROUTER_KEY` in `../../.env`. Get a key at https://openrouter.ai/keys.

## Run

```bash
# Text -> SVG
.venv/bin/python text2svg.py "a flat icon of a fox" \
    --model anthropic/claude-sonnet-4.6

# Image -> SVG (vision models only)
.venv/bin/python im2svg.py ../../samples/sample-0.png \
    --model anthropic/claude-sonnet-4.6
```

## Models

OpenRouter model IDs (verify current list at https://openrouter.ai/models):
- `anthropic/claude-opus-4.7` — strongest, most expensive
- `anthropic/claude-sonnet-4.6` — strong, has vision (default)
- `openai/gpt-4o` — vision, widely available
- `google/gemini-2.5-pro` — vision, big context
- `meta-llama/llama-3.3-70b-instruct:free` — text only, free tier

## Notes

- Frontier LLMs are not trained on SVG specifically; output quality varies.
- `--max-tokens` limits SVG length; increase for complex scenes.
- Output saved as `outputs/llm_api/<stem>.<model_slug>.svg`.
- See `_common.py` for the shared API call + SVG extraction helpers.
