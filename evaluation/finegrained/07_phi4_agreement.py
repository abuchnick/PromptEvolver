#!/usr/bin/env python3
"""Optional: re-judge the Stage 04 cases with Phi-4-mini-instruct.

Measures how often an independent small language model agrees with InternVL3.5 on
answer equivalence. Run it after Stage 04.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from lib.io_utils import jsonl_read, jsonl_write


DEFAULT_ANSWERS = Path("output_finegrained/answers.jsonl")
DEFAULT_QUESTIONS = Path("output_finegrained/questions.jsonl")
DEFAULT_PROMPT = Path(__file__).parent / "prompts" / "equivalence_v1.txt"
DEFAULT_OUTPUT = Path("output_finegrained/answers_phi4.jsonl")
SLM_MODEL = "microsoft/Phi-4-mini-instruct"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--answers", type=Path, default=DEFAULT_ANSWERS)
    p.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    p.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--model", type=str, default=SLM_MODEL)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    answers_rows = jsonl_read(args.answers)
    qidx = {}
    for row in jsonl_read(args.questions):
        for q in row["questions"]:
            qidx[(row["image_id"], q["id"])] = q

    template = args.prompt_template.read_text()

    targets: list[tuple[int, str, int, dict, dict]] = []
    for r in answers_rows:
        for a in r["answers"]:
            if a["resolution_tier"] != "3_equivalence":
                continue
            q = qidx.get((r["image_id"], a["qid"]))
            if q is None:
                continue
            targets.append(
                (r["image_id"], r["method"], r["seed"], a, q)
            )
    print(f"{len(targets)} Stage 04 cases to re-judge with {args.model}.")

    if not targets:
        print("Nothing to do.")
        return

    # snapshot_download workaround: transformers 5.x AutoTokenizer fails to
    # discover tokenizer.json from a bare model_id with cached snapshots; passing
    # a local path bypasses that.
    #
    # trust_remote_code is intentionally False — Phi-4's bundled modeling_phi3.py
    # imports a `LossKwargs` symbol that was removed in transformers 5.x. The
    # Phi3 architecture has been native in transformers since 4.40 (the config
    # declares architectures=['Phi3ForCausalLM'], model_type='phi3'), so the
    # native implementation handles the load cleanly.
    model_path = snapshot_download(args.model)
    print(f"Loading {args.model} from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="auto",
    )
    yes_id = tokenizer.encode("yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("no", add_special_tokens=False)[0]

    start = time.time()
    out_rows = []
    for image_id, method, seed, a, q in targets:
        text = template.format(
            question=q["q"], gold=q["gold"],
            aliases=", ".join(q.get("accepted_aliases", []) or ["<none>"]),
            predicted=a["predicted"],
        )
        messages = [{"role": "user", "content": text}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            logits = model(**inputs).logits[0, -1, :]
        phi_yes = bool(float(logits[yes_id]) > float(logits[no_id]))
        internvl_yes = bool(a["correct"])
        out_rows.append({
            "image_id": image_id, "method": method, "seed": seed,
            "qid": a["qid"], "category": a["category"], "gold": q["gold"],
            "predicted": a["predicted"],
            "internvl_yes": internvl_yes,
            "phi_yes": phi_yes,
            "agree": phi_yes == internvl_yes,
        })
    jsonl_write(args.output, out_rows)
    n = len(out_rows)
    print(f"Wrote {n} rows.")
    n_agree = sum(r["agree"] for r in out_rows)
    print(f"  Phi-4-mini agrees with InternVL3.5 on {n_agree}/{n} = {n_agree / n:.3f}")
    print(f"Elapsed {time.time() - start:.0f}s.")


if __name__ == "__main__":
    main()
