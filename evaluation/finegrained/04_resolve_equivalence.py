#!/usr/bin/env python3
"""Stage 04: decide the unresolved answers with InternVL3.5 in text-only mode.

Stage 03 marks an answer as `pending` when simple string matching cannot decide
it. Here InternVL3.5 judges whether the predicted answer is equivalent to the
gold answer, constrained to yes / no. Updates answers.jsonl in place.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from lib.io_utils import jsonl_read, jsonl_write


DEFAULT_ANSWERS = Path("output_finegrained/answers.jsonl")
DEFAULT_QUESTIONS = Path("output_finegrained/questions.jsonl")
DEFAULT_PROMPT = Path(__file__).parent / "prompts" / "equivalence_v1.txt"
DEFAULT_OUTPUT = Path("output_finegrained/answers.jsonl")
JUDGE_MODEL = "OpenGVLab/InternVL3_5-30B-A3B-HF"
PENDING_TIER = "pending"
RESOLVED_TIER = "3_equivalence"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--model", type=str, default=JUDGE_MODEL)
    p.add_argument("--limit", type=int, default=None,
                   help="Process only first N unresolved answers (smoke test).")
    return p.parse_args()


def build_question_index(questions_rows) -> dict[tuple[int, str], dict]:
    idx = {}
    for row in questions_rows:
        for q in row["questions"]:
            idx[(row["image_id"], q["id"])] = q
    return idx


def main() -> None:
    args = parse_args()
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    rows = jsonl_read(args.answers)
    qidx = build_question_index(jsonl_read(args.questions))
    template = args.prompt_template.read_text()

    # Collect (row_idx, ans_idx, question, predicted) for every unresolved answer.
    targets: list[tuple[int, int, dict, str]] = []
    for ri, r in enumerate(rows):
        for ai, a in enumerate(r["answers"]):
            if a["resolution_tier"] != PENDING_TIER:
                continue
            q = qidx.get((r["image_id"], a["qid"]))
            if q is None:
                continue
            targets.append((ri, ai, q, a["predicted"]))

    if args.limit is not None:
        targets = targets[: args.limit]
    print(f"{len(targets)} unresolved answers to judge with {args.model}.")

    if not targets:
        print("Nothing to do.")
        return

    print(f"Loading {args.model} into vLLM (text-only mode)...")
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        # InternVL family requires the mm config even when used text-only.
        limit_mm_per_prompt={"image": 1},
    )
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=4,
        structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
    )

    # Build all prompts up front, let vLLM batch them.
    prompts: list[str] = []
    for _, _, q, predicted in targets:
        prompts.append(
            template.format(
                question=q["q"],
                gold=q["gold"],
                aliases=", ".join(q.get("accepted_aliases", []) or ["<none>"]),
                predicted=predicted,
            )
        )

    print(f"Generating {len(prompts)} judgments...")
    start = time.time()
    outs = llm.generate(prompts, sampling)
    elapsed = time.time() - start
    print(f"Inference done in {elapsed:.0f}s.")

    # Apply verdicts.
    n_yes = 0
    for (ri, ai, _, _), o in zip(targets, outs):
        correct = o.outputs[0].text.strip().lower().startswith("yes")
        rows[ri]["answers"][ai]["correct"] = correct
        rows[ri]["answers"][ai]["resolution_tier"] = RESOLVED_TIER
        n_yes += correct

    # Recompute per-row aggregates.
    for r in rows:
        n_correct = 0
        per_cat: dict[str, int] = {}
        per_cat_tot: dict[str, int] = {}
        for a in r["answers"]:
            c = int(a["correct"])
            n_correct += c
            per_cat[a["category"]] = per_cat.get(a["category"], 0) + c
            per_cat_tot[a["category"]] = per_cat_tot.get(a["category"], 0) + 1
        r["accuracy"] = n_correct / len(r["answers"]) if r["answers"] else 0.0
        r["per_category_accuracy"] = {
            c: per_cat[c] / per_cat_tot[c] for c in per_cat_tot
        }

    jsonl_write(args.output, rows)

    print(f"Wrote {args.output}: {n_yes}/{len(targets)} judged equivalent.")


if __name__ == "__main__":
    main()
