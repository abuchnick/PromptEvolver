# Evaluation code

Code for two evaluations from the paper:

- `finegrained/`: visual question answering (VQA) and a pairwise VLM judge, comparing PromptEvolver
  with the VLM-Baseline.
- `editing/`: prompt editing of 12 objects, with no fixed seed.

Run all commands from the repository root.

## Setup

```bash
pip install -r evaluation/requirements.txt

# A second environment for the steps that use vLLM
python -m venv .venv-vllm
.venv-vllm/bin/pip install vllm==0.21.0 transformers==5.8.1 pandas pydantic accelerate
```

The answering and judging model is InternVL3.5-30B-A3B. In bfloat16 the weights take about 60 GB, so
use one large GPU.

If vLLM fails while it compiles FlashInfer kernels, run `export VLLM_USE_FLASHINFER_MOE_FP16=0` first.

## Fine-grained evaluation

First run both methods on the same image list (see the main README). Each needs 3 images per prompt
(`--eval-seeds 3`), and the baseline needs `clip-cosine` among its metrics.

```bash
# 1. List the images to compare
python evaluation/finegrained/01_build_manifest.py \
    --ga-run output_batch --baseline-run output_baseline

# 2. Write about 15 questions per target image with Gemini 3 Flash Preview (paid API)
export GEMINI_API_KEY=<your-key>
python evaluation/finegrained/02_generate_questions.py

# 3 to 5. Answer the questions, resolve paraphrases, compare the image pairs
.venv-vllm/bin/python evaluation/finegrained/03_answer_questions.py
.venv-vllm/bin/python evaluation/finegrained/04_resolve_equivalence.py
.venv-vllm/bin/python evaluation/finegrained/05_judge_pairwise.py

# 6. Accuracy, win rate and significance tests
python evaluation/finegrained/06_aggregate.py

# Optional: how often Phi-4-mini agrees with the paraphrase decisions
python evaluation/finegrained/07_phi4_agreement.py
```

Stages 2, 3 and 5 skip finished images, so an interrupted run can be started again. The prompts are
in `finegrained/prompts/`. In the output files, `ga` means PromptEvolver.

## Prompt editing

For every object in `editing/config.json` we generate a source image, for example "a red jacket", and
change its color in three ways: a short prompt ("a blue jacket"), our recovered prompt with the color
word replaced, and FLUX.1-Kontext.

```bash
python evaluation/editing/01_generate_sources.py
python evaluation/editing/02_invert.py
python evaluation/editing/03_edit_ours.py
python evaluation/editing/04_edit_kontext.py
.venv-vllm/bin/python evaluation/editing/05_evaluate.py
python evaluation/editing/06_make_grid.py
```

Results are written to `output_editing/`. Every generation uses a new random seed, so your images will
differ from those in the paper. Use `--limit 1` to try a single object.
