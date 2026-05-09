# raster_vtrace pipeline

Two-stage baseline: text → raster image (diffusion) → vector (VTracer geometric tracing).
No ML in the trace step — VTracer is a Rust port of a classical region-growing
tracer. Useful as a comparison point against the autoregressive VLM approaches.

## Setup

```bash
uv venv --python 3.12 .venv
.venv/bin/uv pip install diffusers transformers accelerate torch torchvision \
    sentencepiece protobuf vtracer pillow
```

## Run

```bash
# Text → SVG (SDXL-Turbo + VTracer)
.venv/bin/python text2svg.py "a flat icon of a fox, geometric, no shading"

# Existing raster → SVG (VTracer only — no GPU needed)
.venv/bin/python trace.py ../../samples/sample-0.png
```

## Notes

- Default raster model is **SDXL-Turbo** (~7GB fp16, single-step) — fits 12GB easily.
- For better composition, swap `MODEL_ID` to `stabilityai/stable-diffusion-xl-base-1.0` and bump `--steps 25 --guidance 7.0`.
- Flux-schnell would give better text alignment but needs >12GB at fp16; would require bitsandbytes 4-bit or `quanto` int8. Add later if needed.
- VTracer is geometry-only — outputs many overlapping color regions. Compare against StarVector/OmniSVG which produce semantically structured SVGs.
