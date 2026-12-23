# PromptEvolver

**Prompt Inversion through Evolutionary Optimization in Natural-Language Space** (WACV 2027)

Asaf Buchnick, Aviv Shamsian, Aviv Navon, Ethan Fetaya. Bar-Ilan University.

[Project page](https://abuchnick.github.io/PromptEvolver/) | [Paper](https://arxiv.org/abs/2604.06061) | [Video](https://www.youtube.com/watch?v=sveyBTRsQcA)

Given an input image, recover the text prompt that could have generated it. The method uses
Vision-Language Models (VLMs) to caption images, Text-to-Image (T2I) diffusion models to
regenerate images, and image-to-image similarity metrics to evaluate caption quality. Captions
are iteratively refined with a genetic algorithm whose crossover and mutation operators are
performed by the VLM while it observes the target image.

This is the reference implementation of our WACV 2027 paper.

## Installation

```bash
git clone https://github.com/abuchnick/PromptEvolver.git
cd PromptEvolver
pip install -r requirements.txt
```

**Requirements:** Python 3.11 or newer (tested with 3.13) and a CUDA GPU. With the default models, the
search ran within 40 GB of GPU memory, or 32 GB with `--offload-to-cpu` (slower). 24 GB was not enough.

## Quick Start

Run all commands from the repository root (`run_dataset.py` shells out to `src/evo_pipeline.py`).

### VLM Baseline (per-metric selection)

Generate N prompts per image in a single pass and select the best prompt **independently under
each metric** (this is the `VLM-Baseline` reported in the paper):

```bash
python scripts/run_baseline.py \
    --image-list images.txt \
    --output-dir ./output_baseline \
    --num-prompts 60 \
    --metrics dreamsim clip-cosine blip-cosine openclip-siglip
```

A single image works too via `--input-images path/to/image.jpg`.

### Genetic Algorithm (our method)

Evolve captions over multiple generations using image-aware crossover and mutation:

```bash
python src/evo_pipeline.py \
    --input-images path/to/image.jpg \
    --evolution-mode ga \
    --population-size 10 \
    --num-generations 5 \
    --eval-seeds 3 \
    --mutation-rate 0.1 \
    --similarity-model clip-cosine \
    --disable-wandb \
    --output-dir ./output_ga
```

### Batch processing

```bash
python scripts/run_dataset.py \
    --image-list images.txt \
    --evolution-mode ga \
    --output-dir ./output_batch \
    --population-size 10 \
    --num-generations 5 \
    --disable-wandb
```

Remove `--disable-wandb` to log runs to Weights & Biases.

## Key Options

### Model Selection

| Flag | Default | Choices |
|------|---------|---------|
| `--vlm-model` | `qwen-3-vl` | `qwen-3-vl`, `qwen-3-vl-thinking`, `qwen-2.5-vl`, `gemma-3-12b` |
| `--diffusion-model` | `flux-klein` | `flux-klein`, `sdxl-turbo`, `sd3.5-turbo` |
| `--similarity-model` | `clip-cosine` | `clip-cosine`, `blip-cosine`, `dreamsim`, `openclip-siglip` |

`dreamsim` is image-to-image only — use it for GA (`--similarity-model`) and for the baseline
metrics, but not as a baseline image-text scorer.

### Evolution Parameters (paper defaults)

| Flag | Default | Paper symbol | Description |
|------|---------|--------------|-------------|
| `--population-size` | `10` | N | Prompts per generation |
| `--num-generations` | `5` | T | Number of evolution iterations |
| `--eval-seeds` | `3` | K | Renderings per prompt for fitness |
| `--mutation-rate` | `0.1` | p_m | Probability of mutation after crossover |

### Other

| Flag | Default | Description |
|------|---------|-------------|
| `--template-mode` | `structured` | `structured` (step-by-step reasoning) or `minimal` (task-only) |
| `--max-thinking-tokens` | `1024` | Chain-of-thought budget for `qwen-3-vl-thinking` |
| `--offload-to-cpu` | off | CPU offloading to reduce VRAM (slower) |
| `--disable-wandb` | off | Disable Weights & Biases logging |
| `--auxiliary-similarity-models` | `[]` | Extra metrics to report alongside the primary one |

VLM outputs are truncated to 77 tokens to match the CLIP text-encoder limit shared by the T2I
models.

## Output Structure

```
output/
├── evolution.log
├── evolution_summary.json
└── image_000/
    ├── original.png
    ├── baseline_captions.json    # baseline mode
    ├── initial_population.json   # GA mode
    ├── evolution_history.json    # GA mode
    ├── results.json
    ├── baseline/                 # best baseline images
    └── evolved/                  # best evolved images (GA mode)
```

## Environment

Set `HF_HOME` and `HF_TOKEN` for HuggingFace model access; select the GPU with
`CUDA_VISIBLE_DEVICES`.

```bash
export HF_HOME=/path/to/hf-cache
export HF_TOKEN=<your-huggingface-token>
export CUDA_VISIBLE_DEVICES=0
```

## Evaluation code

[`evaluation/`](evaluation/README.md) contains the fine-grained VQA and VLM-judge evaluation and the
prompt editing experiment from the paper.

## Citation

```bibtex
@inproceedings{buchnick2027promptevolver,
  title     = {PromptEvolver: Prompt Inversion through Evolutionary Optimization in Natural-Language Space},
  author    = {Buchnick, Asaf and Shamsian, Aviv and Navon, Aviv and Fetaya, Ethan},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

The code is released under the [MIT License](LICENSE). The models and datasets it uses have their own
licenses.
