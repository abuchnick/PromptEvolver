#!/usr/bin/env python3
"""Stage 03: answer every question on every candidate image with InternVL3.5.

Loads OpenGVLab/InternVL3_5-30B-A3B-HF via vLLM, answers all
(candidate, question) pairs (2 methods × 3 seeds × ~15 questions per image), and applies the deterministic
tier 0-2 resolver from lib/scoring.py. Unresolved cases get
`resolution_tier="pending"` and are handled by Stage 04.

Needs one GPU with enough memory for the 30B model in bfloat16 (~60 GB).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from lib.io_utils import (
    jsonl_append,
    jsonl_iter,
    jsonl_read,
)
from lib.scoring import resolve_answer


DEFAULT_MANIFEST = Path("output_finegrained/manifest.csv")
DEFAULT_QUESTIONS = Path("output_finegrained/questions.jsonl")
DEFAULT_OUTPUT = Path("output_finegrained/answers.jsonl")
DEFAULT_PROMPT = Path(__file__).parent / "prompts" / "answer_v1.txt"
ANSWER_MODEL = "OpenGVLab/InternVL3_5-30B-A3B-HF"
SEEDS = (0, 1, 2)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT)
    p.add_argument("--model", type=str, default=ANSWER_MODEL)
    p.add_argument("--limit", type=int, default=None,
                   help="Process only first N images (smoke test).")
    p.add_argument("--batch-size", type=int, default=64)
    return p.parse_args()


def already_done_keys(output: Path) -> set[tuple[int, str, int]]:
    if not output.exists():
        return set()
    return {(r["image_id"], r["method"], r["seed"]) for r in jsonl_iter(output)}


def build_jobs(manifest, questions, skip):
    """Yield (key, candidate_path, question_bank) tuples — one per candidate image."""
    qbank_by_id = {row["image_id"]: row["questions"] for row in questions}
    for _, row in manifest.iterrows():
        image_id = int(row["image_id"])
        qbank = qbank_by_id.get(image_id)
        if not qbank:
            continue
        for method in ("ga", "baseline"):
            for seed in SEEDS:
                key = (image_id, method, seed)
                if key in skip:
                    continue
                candidate_path = row[f"{method}_seed_{seed}"]
                yield key, candidate_path, qbank


def main() -> None:
    args = parse_args()
    from vllm import LLM, SamplingParams
    from PIL import Image

    manifest = pd.read_csv(args.manifest)
    if args.limit is not None:
        manifest = manifest.head(args.limit)
    questions = jsonl_read(args.questions)
    skip = already_done_keys(args.output)
    template = args.prompt_template.read_text()

    jobs = list(build_jobs(manifest, questions, skip))
    print(f"Processing {len(jobs)} candidate-image jobs "
          f"(skipping {len(skip)} already done).")

    # Resolve model ID to a local snapshot path. Workaround for a transformers
    # 5.x regression where AutoTokenizer.from_pretrained(model_id) fails to
    # discover tokenizer.json in cached snapshots — only direct local paths work.
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor
    model_path = snapshot_download(args.model)
    print(f"Loading {args.model} from {model_path} into vLLM...")
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        max_model_len=8192,
        limit_mm_per_prompt={"image": 1},
    )
    processor = AutoProcessor.from_pretrained(model_path)
    sampling = SamplingParams(temperature=0.0, max_tokens=24)

    start = time.time()
    for idx, (key, candidate_path, qbank) in enumerate(jobs):
        image_id, method, seed = key
        image = Image.open(candidate_path).convert("RGB")

        # One prompt per question for this candidate.
        # InternVLProcessor.apply_chat_template renders the structured
        # content list into the model's prompt format, inserting the
        # correct <IMG_CONTEXT> placeholder (which vLLM's mm_processor
        # then expands to image_seq_length=256 image tokens per image).
        prompts = []
        for q in qbank:
            text = template.format(question=q["q"])
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ],
            }]
            prompt_str = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append({
                "prompt": prompt_str,
                "multi_modal_data": {"image": image},
            })

        outs = llm.generate(prompts, sampling)
        answers = []
        per_cat = {}
        per_cat_tot = {}
        n_correct = 0
        for q, o in zip(qbank, outs):
            pred = o.outputs[0].text.strip()
            ok, tier = resolve_answer(
                predicted=pred, gold=q["gold"],
                aliases=q.get("accepted_aliases", []),
            )
            # Pending → False here; Stage 04 may flip to True later.
            correct = bool(ok) if ok is not None else False
            n_correct += int(correct)
            answers.append({
                "qid": q["id"], "category": q["category"], "gold": q["gold"],
                "predicted": pred, "correct": correct, "resolution_tier": tier,
            })
            per_cat[q["category"]] = per_cat.get(q["category"], 0) + int(correct)
            per_cat_tot[q["category"]] = per_cat_tot.get(q["category"], 0) + 1

        jsonl_append(args.output, {
            "image_id": image_id, "method": method, "seed": seed,
            "answers": answers,
            "accuracy": n_correct / len(qbank) if qbank else 0.0,
            "per_category_accuracy": {
                c: per_cat[c] / per_cat_tot[c] for c in per_cat_tot
            },
        })

        if (idx + 1) % 25 == 0:
            elapsed = time.time() - start
            eta = (len(jobs) - (idx + 1)) * elapsed / (idx + 1)
            print(f"  [{idx + 1}/{len(jobs)}] elapsed={elapsed:.0f}s "
                  f"eta={eta:.0f}s")
    print(f"Done in {time.time() - start:.0f}s.")


if __name__ == "__main__":
    main()
