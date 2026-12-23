#!/usr/bin/env python3
"""Step 5: judge edit success and identity preservation with InternVL3.5.

Edit success: is the main color of the object the new color?
Identity: which of ours / naive better keeps the source object's design, ignoring
color? Asked in both image orders with several sampled votes, then majority.
"""
import argparse
import json

from common import JUDGE_MODEL, SHADES, add_common_args, data_uri, load_config

COLOR_Q = "What is the main color of the {object}? Answer in one word."
IDENTITY_Q = ("Image 1 is a reference photo of a {object}. Image 2 and Image 3 are two "
              "edited versions. Ignoring any difference in color, which one better "
              "preserves the specific design, shape and details of the {object} in "
              "Image 1? Answer only '2' or '3'.")
METHODS = ("naive", "ours", "kontext")


def message(paths, text):
    images = [{"type": "image_url", "image_url": {"url": data_uri(p)}} for p in paths]
    return [{"role": "user", "content": images + [{"type": "text", "text": text}]}]


def color_ok(answer, color):
    answer = answer.strip().lower()
    return any(w in answer for w in [color] + SHADES.get(color, []))


def voted_method(answer, first, second):
    """The method the judge chose, or None if the answer is not 2 or 3."""
    return first if "2" in answer else (second if "3" in answer else None)


def summarize(color, votes):
    success = {}
    for m in METHODS:
        ok = [c[m]["ok"] for c in color.values() if m in c]
        success[m] = sum(ok) / len(ok) if ok else None
    fractions = {t: sum(v == "ours" for v in vs) / len(vs) for t, vs in votes.items()}
    return {
        "edit_success": success,
        "identity": {
            "ours_wins": sum(f > 0.5 for f in fractions.values()),
            "naive_wins": sum(f < 0.5 for f in fractions.values()),
            "ties": sum(f == 0.5 for f in fractions.values()),
            "mean_vote_fraction_ours": (
                sum(fractions.values()) / len(fractions) if fractions else None),
            "per_object": fractions,
        },
        "color_answers": color,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_common_args(ap)
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--votes", type=int, default=3, help="Votes per image order.")
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    color_jobs, identity_jobs = [], []
    for e in load_config(args.limit):
        d = args.output_dir / e["tag"]
        for m in METHODS:
            if (d / f"{m}.png").exists():
                color_jobs.append((e, m, message([d / f"{m}.png"],
                                                 COLOR_Q.format(**e))))
        if all((d / f"{n}.png").exists() for n in ("source", "naive", "ours")):
            for first, second in (("ours", "naive"), ("naive", "ours")):
                paths = [d / f"{n}.png" for n in ("source", first, second)]
                identity_jobs.append((e["tag"], first, second,
                                      message(paths, IDENTITY_Q.format(**e))))
    if not color_jobs:
        raise SystemExit(f"No edited images found in {args.output_dir}")

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, trust_remote_code=True, dtype="bfloat16",
              max_model_len=8192, limit_mm_per_prompt={"image": 3},
              tensor_parallel_size=args.num_gpus, enforce_eager=True)

    color = {}
    outputs = llm.chat([j[-1] for j in color_jobs],
                       SamplingParams(temperature=0.0, max_tokens=8))
    for (e, m, _), out in zip(color_jobs, outputs):
        answer = out.outputs[0].text.strip()
        color.setdefault(e["tag"], {})[m] = {
            "answer": answer, "ok": color_ok(answer, e["dst_color"])}

    votes = {}
    if identity_jobs:
        outputs = llm.chat(
            [j[-1] for j in identity_jobs],
            SamplingParams(temperature=args.temperature, n=args.votes, max_tokens=8, seed=0))
        for (tag, first, second, _), out in zip(identity_jobs, outputs):
            votes.setdefault(tag, []).extend(
                voted_method(o.text, first, second) for o in out.outputs)

    summary = summarize(color, votes)
    (args.output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("edit_success", "identity")}, indent=2))


if __name__ == "__main__":
    main()
