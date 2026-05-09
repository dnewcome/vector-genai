# StarVector pipeline

Autoregressive VLM that emits SVG code from images. ServiceNow Research / Mila / ETS Montreal.

- Paper: https://arxiv.org/abs/2312.11556
- Code: https://github.com/joanrod/star-vector (vendored at `./star-vector/`)
- License: Apache 2.0
- Models: `starvector/starvector-1b-im2svg` (~2GB fp16), `starvector/starvector-8b-im2svg` (~16GB fp16; needs 4-bit on a 12GB card)

## Setup

```bash
# venv already created with uv
uv venv --python 3.11 .venv
VIRTUAL_ENV=$(pwd)/.venv uv pip install --python .venv/bin/python -e ./star-vector
```

**Note:** `flash-attn==2.7.3` is commented out in `star-vector/pyproject.toml` because it requires nvcc and ~10 min compile from source. The code falls back to non-flash attention via `is_flash_attn_2_available()` checks.

### HuggingFace authentication required

StarVector pulls the **gated** `bigcode/starcoderbase-1b` tokenizer (and `bigcode/starcoder2-7b` for the 8B model). You must:

1. Accept the license at https://huggingface.co/bigcode/starcoderbase-1b
2. Create a token at https://huggingface.co/settings/tokens
3. `.venv/bin/huggingface-cli login` and paste the token

## Run

```bash
.venv/bin/python run_im2svg.py ../../samples/sample-0.png --model 1b
# outputs/starvector/sample-0.1b.svg
# outputs/starvector/sample-0.1b.preview.png
```
