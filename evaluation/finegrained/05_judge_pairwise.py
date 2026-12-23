#!/usr/bin/env python3
"""Stage 05: pairwise InternVL3.5 judge — GA vs. baseline per seed-aligned pair.

3 judgments per image (one per seed pair), GA shown as A or B at random.
JSON output enforced via vLLM `StructuredOutputsParams` (xgrammar backend).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd

from lib.io_utils import (
    jsonl_append,
    jsonl_iter,
)
from lib.schemas import judge_json_schema


DEFAULT_MANIFEST = Path("output_finegrained/manifest.csv")
DEFAULT_OUTPUT = Path("output_finegrained/judgments.jsonl")
DEFAULT_PROMPT = Path(__file__).parent / "prompts" / "judge_v1.txt"
JUDGE_MODEL = "OpenGVLab/InternVL3_5-30B-A3B-HF"
SEEDS = (0, 1, 2)
SEED_FOR_PERMUTATION = 13


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT)
    p.add_argument("--model", type=str, default=JUDGE_MODEL)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def already_done_keys(output: Path) -> set[tuple[int, int]]:
    if not output.exists():
        return set()
    return {(r["image_id"], r["seed"]) for r in jsonl_iter(output)}


def main() -> None:
    args = parse_args()
    from vllm import LLM, SamplingParams
    from PIL import Image
    from vllm.sampling_params import StructuredOutputsParams

    manifest = pd.read_csv(args.manifest)
    if args.limit is not None:
        manifest = manifest.head(args.limit)
    skip = already_done_keys(args.output)
    template = args.prompt_template.read_text()

    rng = random.Random(SEED_FOR_PERMUTATION)
    jobs = []
    for _, row in manifest.iterrows():
        image_id = int(row["image_id"])
        for seed in SEEDS:
            if (image_id, seed) in skip:
                continue
            ga_as_A = rng.random() < 0.5
            jobs.append({
                "image_id": image_id, "seed": seed,
                "ga_as_A": ga_as_A,
                "original": row["original_path"],
                "ga_path": row[f"ga_seed_{seed}"],
                "baseline_path": row[f"baseline_seed_{seed}"],
            })
    print(f"Processing {len(jobs)} judgments (skipping {len(skip)} already done).")

    # Resolve model ID to a local snapshot path. Workaround for a transformers
    # 5.x regression where AutoTokenizer.from_pretrained(model_id) fails to
    # discover tokenizer.json in cached snapshots — only direct local paths work.
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor
    model_path = snapshot_download(args.model)
    print(f"Loading {args.model} from {model_path} into vLLM...")
    llm = LLM(
        model=model_path, dtype="bfloat16",
        max_model_len=16384, limit_mm_per_prompt={"image": 3},
    )
    processor = AutoProcessor.from_pretrained(model_path)
    sampling = SamplingParams(
        temperature=0.0, max_tokens=256,
        structured_outputs=StructuredOutputsParams(json=judge_json_schema()),
    )

    start = time.time()
    for idx, job in enumerate(jobs):
        a_path = job["ga_path"] if job["ga_as_A"] else job["baseline_path"]
        b_path = job["baseline_path"] if job["ga_as_A"] else job["ga_path"]
        images = [
            Image.open(job["original"]).convert("RGB"),
            Image.open(a_path).convert("RGB"),
            Image.open(b_path).convert("RGB"),
        ]
        # Three image content blocks with explicit text labels so the
        # model knows which is which. Processor inserts <IMG_CONTEXT>
        # for each image; vLLM's mm_processor expands each to 256 tokens.
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "REFERENCE image:\n"},
                {"type": "image"},
                {"type": "text", "text": "CANDIDATE A:\n"},
                {"type": "image"},
                {"type": "text", "text": "CANDIDATE B:\n"},
                {"type": "image"},
                {"type": "text", "text": template},
            ],
        }]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        outs = llm.generate(
            [{"prompt": prompt_text, "multi_modal_data": {"image": images}}],
            sampling,
        )
        choice_obj = json.loads(outs[0].outputs[0].text)
        raw_choice = choice_obj["choice"]
        if raw_choice == "tie":
            ga_won = None
        else:
            ga_won = (raw_choice == "A") == job["ga_as_A"]

        jsonl_append(args.output, {
            "image_id": job["image_id"], "seed": job["seed"],
            "ga_position": "A" if job["ga_as_A"] else "B",
            "baseline_position": "B" if job["ga_as_A"] else "A",
            "raw_choice": raw_choice,
            "ga_won": ga_won,
            "confidence": int(choice_obj["confidence"]),
            "primary_reason": choice_obj["primary_reason"],
        })
        if (idx + 1) % 50 == 0:
            elapsed = time.time() - start
            eta = (len(jobs) - (idx + 1)) * elapsed / (idx + 1)
            print(f"  [{idx + 1}/{len(jobs)}] elapsed={elapsed:.0f}s eta={eta:.0f}s")
    print(f"Done in {time.time() - start:.0f}s.")


if __name__ == "__main__":
    main()
