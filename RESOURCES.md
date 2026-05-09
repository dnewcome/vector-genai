# AI Vector Graphics — Resources

Survey of approaches for **text → SVG** and **image → SVG**, organized by method family. Last updated 2026-05-03.

## TL;DR — pick by approach

| Family | Strengths | Weaknesses | Representative |
|---|---|---|---|
| **Autoregressive VLM** (image/text → SVG tokens) | Fast inference, single forward pass, clean SVG code | Bounded by training distribution (icons/logos best) | StarVector, OmniSVG, IconShop |
| **LLM + diffusion hybrid** (LLM drafts SVG, diffusion guides details) | Most flexible prompts, human-in-loop friendly | Multi-stage, slower, API costs | Chat2SVG |
| **Diffusion + differentiable rasterization** (optimize paths against a SD prior) | High visual fidelity, style control | Per-image optimization (minutes per SVG), GPU-heavy | VectorFusion, SVGDreamer, DiffSketcher |
| **Latent SVG diffusion** (diffusion in vector latent space) | Fast at inference, globally coherent | Newer, fewer pretrained checkpoints | SVGFusion |
| **Classical tracing** (raster → vector via geometry) | Deterministic, no GPU, mature | Loses semantics, ugly on photographs | VTracer, Potrace, Autotrace |

---

## Autoregressive VLMs (image/text → SVG code)

### StarVector ([HF](https://huggingface.co/starvector/starvector-8b-im2svg) · [paper](https://arxiv.org/abs/2312.11556) · [code](https://github.com/joanrod/star-vector))
- **Tasks:** image-to-SVG, text-to-SVG
- **Architecture:** ViT image encoder + LLM adapter + LLM that emits SVG tokens
- **Sizes:** 1B and 8B; **License:** Apache 2.0
- **Trained on:** SVG-Stack (2M SVGs — icons, logos, charts, fonts). *Not* trained on natural images.
- **Why it matters:** Strong DinoScore on icons/fonts/emoji; clean off-the-shelf inference via `transformers`.

### OmniSVG ([paper](https://arxiv.org/html/2504.06263) · [code](https://github.com/OmniSVG/OmniSVG) · [HF](https://huggingface.co/OmniSVG))
- **Tasks:** text-to-SVG, image-to-SVG, character-reference SVG
- **Backbone:** Qwen2.5-VL + SVG tokenizer (Move/Line/Cubic/Arc/Close)
- **Sizes:** 4B and 8B; **Dataset:** MMSVG-2M (1.1M icons + 500k illustrations + 400k anime characters)
- **Reported to beat StarVector and IconShop on complex/colored illustrations.** Likely the strongest open VLM-based SVG generator as of early 2026.

### IconShop
- Autoregressive but **monochrome icons only**. Faster than optimization-based methods, narrower scope.

---

## LLM + diffusion hybrid

### Chat2SVG ([code](https://github.com/kingnobro/Chat2SVG) · CVPR 2025 · [project](https://chat2svg.github.io/))
- **Pipeline:**
  1. LLM (Claude/OpenAI) drafts a template SVG from text
  2. SDXL + ControlNet (tile) renders detailed reference; SAM segments new shapes; shapes added back to SVG
  3. DiffVG-based differentiable refinement of paths/colors
- **Deps:** Anthropic/OpenAI API, SDXL+ControlNet, SAM, DiffVG, picosvg
- **Notable:** human-in-loop checkpoints between stages. Highest visual quality of the LLM-driven approaches.

---

## Diffusion + differentiable rasterization

These optimize SVG paths directly so that, when rasterized through DiffVG, the rendered image matches a Stable Diffusion prior (via SDS or score distillation).

- **VectorFusion** ([project](https://vectorfusion.github.io/) · [unofficial code](https://github.com/ximinng/VectorFusion-pytorch)) — CVPR 2023; samples a raster from SD then traces with LIVE; SDS refinement.
- **SVGDreamer** ([paper](https://arxiv.org/html/2312.16476v7) · [HF blog](https://huggingface.co/blog/xingxm/svgdreamer)) — CVPR 2024; semantic-driven image vectorization (SIVE) + vectorized particle-based score distillation (VPSD). Best editability/diversity in this family but slow.
- **DiffSketcher** — text-guided sketches via latent diffusion (NeurIPS 2023).

### Building block: DiffVG
- The differentiable SVG rasterizer that powers most optimization methods. SIGGRAPH Asia 2020, [Tzu-Mao Li](https://github.com/BachiLi/diffvg).

### Building block: LIVE
- Layer-wise Image Vectorization — used by VectorFusion to convert SD samples into layered SVG.

---

## Latent SVG diffusion

### SVGFusion ([paper](https://arxiv.org/abs/2412.10437))
- **VP-VAE** jointly encodes SVG code + rendered raster into a latent
- **VS-DiT** is a diffusion transformer over that latent
- Promising direction: feed-forward (no per-image optimization), globally coherent. Worth tracking for code release.

### Style Customization for T2V ([SIGGRAPH 2025](https://dl.acm.org/doi/10.1145/3721238.3730707))
- Two-stage: pretrain a T2V diffusion model with path-level repr, then distill style from customized T2I models. Style transfer for vector outputs.

---

## Unified prototyping toolkit

### PyTorch-SVGRender ([repo](https://github.com/ximinng/PyTorch-SVGRender), MPL-2.0)
Single library bundling: CLIPDraw, StyleCLIPDraw, CLIPFont, VectorFusion, DiffSketcher, Word-As-Image, SVGDreamer (text-to-SVG); DiffVG, LIVE, CLIPasso, CLIPascene (image-to-SVG). **Best starting point if you want to A/B several optimization-based methods without separate environments.**

---

## Classical tracing (no ML, useful as baselines or post-processing)

- **VTracer** — Rust, fast, color-aware. Often used as the final raster→vector step after generating a raster image with SD/Flux.
- **Potrace** — Bitmap → vector, monochrome, mature. Used by Inkscape's "Trace Bitmap".
- **Autotrace** — Older alternative to Potrace.

---

## Datasets

- **SVG-Stack** (2M, icons/logos/charts/fonts) — StarVector's training set
- **MMSVG-2M** ([HF](https://huggingface.co/OmniSVG)) — icons + illustrations + anime characters
- **FIGR-8** — flat icon set, common benchmark
- **SVG-Bench** — eval suite from StarVector paper

---

## Open questions for our prototypes

1. **Photorealistic image → editable SVG?** All current methods degrade hard on natural images. The closest practical pipeline is `Flux/SD generates clean illustration → VTracer or LIVE traces it → optional optimization refinement`.
2. **Constrained generation?** Forcing valid SVG from an LLM is non-trivial — grammar-constrained sampling vs. post-hoc validation.
3. **Editability vs fidelity tradeoff?** Optimization methods produce many overlapping paths; AR VLMs produce cleaner but lower-fidelity SVGs.

## Prototype candidates (proposed)

A. **StarVector or OmniSVG image→SVG** as a single-shot baseline (HF, just transformers — quickest to stand up).
B. **VTracer + Flux/SDXL** as a "raster-first" baseline — text → image → trace.
C. **Chat2SVG** as the high-quality reference (most complex setup, requires API keys + GPU for SDXL+SAM).
D. **PyTorch-SVGRender** to evaluate VectorFusion / SVGDreamer side-by-side.
