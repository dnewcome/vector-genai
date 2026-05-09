# Chat2SVG pipeline

Three-stage SVG generation: LLM template → SDXL+ControlNet+SAM detail → DiffVG optimization.

- Paper: https://arxiv.org/abs/2411.16602 (CVPR 2025)
- Code: https://github.com/kingnobro/Chat2SVG (vendored at `./Chat2SVG/`)

## Setup

```bash
uv venv --python 3.10 .venv
.venv/bin/uv pip install torch==2.5.1 torchvision==0.20.1
.venv/bin/uv pip install -r Chat2SVG/requirements.txt
```

### Local patches

- `Chat2SVG/utils/gpt.py` — added an **OpenRouter** backend (third option alongside Claude / Wildcard). Auto-detects when `OPENROUTER_KEY` is set in the project's `.env`. Honors `CHAT2SVG_MAX_TOKENS` to cap output (default 2000) for free-tier credit caps.
- `Chat2SVG/requirements.txt` — `visdom` removed (never imported; build fails because it doesn't declare `pkg_resources` as a build dep).
- `Chat2SVG/1_template_generation/main.py` — `import ImageReward` moved inside `select_best_svg` (module-level import breaks against current transformers; lazy import lets `--reward_model CLIP` work without it).

## Run stage 1 (template generation, LLM only)

```bash
cd Chat2SVG/1_template_generation
../../.venv/bin/python main.py \
    --target apple \
    --output_path /home/dan/sandbox/dnewcome/vector-genai/outputs/chat2svg \
    --output_folder smoke \
    --model anthropic/claude-sonnet-4.6 \
    --refine_iter 1 \
    --reward_model CLIP
```

Available targets are defined in `Chat2SVG/utils/util.py → get_prompt()`:
`apple, bonsai, daisy, ice_cream, lighthouse, penguin`, plus more.

Outputs:
- `outputs/chat2svg/<folder>/<target>_template.svg` — best SVG (selected by CLIP/ImageReward)
- `outputs/chat2svg/<folder>/stage_1/svg_logs/` — all candidates
- `outputs/chat2svg/<folder>/stage_1/raw_logs/` — raw LLM responses

## Stages 2 & 3 (not yet wired)

- **Stage 2** (detail enhancement, SDXL + ControlNet + SAM): downloads ~12GB of weights via `2_detail_enhancement/download_models.sh`. Will need careful sequential model loading on a 12GB GPU.
- **Stage 3** (DiffVG optimization): requires nvcc (`sudo apt install nvidia-cuda-toolkit`) + cmake to build the differentiable rasterizer.

## Tuning notes

- `--refine_iter 2` (default) does the visual rectification twice; `1` is enough for a smoke test and saves tokens.
- `CHAT2SVG_MAX_TOKENS=4000 .venv/bin/python main.py ...` if you've topped up OpenRouter credit and want longer SVGs.
- The full multi-turn dialogue per target is ~10-15k input tokens. Free-tier OpenRouter credit (~2666 per request) is enough for one or two turns; the third turn (`svg_refine`) may exceed budget. Top up at https://openrouter.ai/settings/credits.
