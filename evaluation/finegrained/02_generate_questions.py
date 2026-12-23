#!/usr/bin/env python3
"""Stage 02: generate ~15 short-answer questions per reference image.

Uses Gemini 3 Flash Preview via google-genai SDK with response_schema for
guaranteed JSON output. Concurrent with a small semaphore so we stay
well under the project's rate limits.

Required env: GEMINI_API_KEY (or GOOGLE_API_KEY).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from pydantic import ValidationError

from lib.io_utils import jsonl_append, jsonl_iter
from lib.schemas import (
    QuestionBank,
    question_bank_gemini_schema,
)


DEFAULT_MANIFEST = Path("output_finegrained/manifest.csv")
DEFAULT_OUTPUT = Path("output_finegrained/questions.jsonl")
DEFAULT_FAILURES = Path("output_finegrained/questions_failures.jsonl")
DEFAULT_PROMPT = Path(__file__).parent / "prompts" / "question_gen_v1.txt"


class BlockedResponseError(Exception):
    """Gemini returned no text (safety filter, recitation, or similar)."""
    def __init__(self, image_id: int, finish_reason: str) -> None:
        super().__init__(f"image {image_id}: blocked (finish_reason={finish_reason})")
        self.image_id = image_id
        self.finish_reason = finish_reason


GENERATOR_MODEL = "gemini-3-flash-preview"
PROMPT_VERSION = "v1"
CONCURRENCY = 5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--failures", type=Path, default=DEFAULT_FAILURES,
                   help="JSONL log for images blocked by Gemini safety filter.")
    p.add_argument("--prompt-template", type=Path, default=DEFAULT_PROMPT)
    p.add_argument("--limit", type=int, default=None,
                   help="Generate for only the first N images (smoke test). Equivalent to --start 0 --end N. Overridden by --start/--end if set.")
    p.add_argument("--start", type=int, default=None,
                   help="Manifest row index (inclusive) to start from.")
    p.add_argument("--end", type=int, default=None,
                   help="Manifest row index (exclusive) to stop at.")
    p.add_argument("--model", type=str, default=GENERATOR_MODEL)
    return p.parse_args()


def load_image_as_part(path: str):
    """Read an image into a {mime_type, data} dict for the Gemini SDK."""
    from google.genai import types  # imported here to keep top-level optional

    img = Image.open(path).convert("RGB")
    # Re-encode at moderate quality to keep payload small.
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def already_done_ids(output: Path) -> set[int]:
    if not output.exists():
        return set()
    return {row["image_id"] for row in jsonl_iter(output)}


async def generate_one(client, model_name: str, prompt: str,
                       image_id: int, image_path: str,
                       sem: asyncio.Semaphore) -> dict:
    """Generate one image's question bank, returning the JSONL row."""
    from google.genai import types

    image_part = load_image_as_part(image_path)
    # Relax safety thresholds for an academic eval over pre-existing public images.
    # Gemini's default thresholds block too aggressively on COCO photos of people, etc.
    safety = [
        types.SafetySetting(category=cat, threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH)
        for cat in (
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        )
    ]
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=question_bank_gemini_schema(),
        temperature=0.2,
        max_output_tokens=8192,
        safety_settings=safety,
    )

    async with sem:
        # Retry with exponential backoff on rate limit / transient errors.
        last_err = None
        for attempt in range(5):
            try:
                response = await client.aio.models.generate_content(
                    model=model_name,
                    contents=[image_part, prompt],
                    config=config,
                )
                if response.text is None:
                    # Safety filter / recitation / other no-text response — don't retry.
                    finish = "unknown"
                    cands = getattr(response, "candidates", None) or []
                    if cands and getattr(cands[0], "finish_reason", None):
                        finish = str(cands[0].finish_reason)
                    raise BlockedResponseError(image_id, finish)
                bank = QuestionBank.model_validate_json(response.text)
                return {
                    "image_id": image_id,
                    "questions": [q.model_dump() for q in bank.questions],
                    "generator_model": model_name,
                    "generator_prompt_version": PROMPT_VERSION,
                }
            except BlockedResponseError:
                raise  # do not retry safety blocks
            except Exception as e:  # noqa: BLE001 — SDK error types vary
                last_err = e
                await asyncio.sleep(2.0 ** attempt)
        raise RuntimeError(f"image {image_id}: gave up after retries: {last_err}")


async def main_async(args: argparse.Namespace) -> None:
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
    client = genai.Client(api_key=api_key)

    df = pd.read_csv(args.manifest)
    if args.start is not None or args.end is not None:
        df = df.iloc[args.start or 0 : args.end]
    elif args.limit is not None:
        df = df.head(args.limit)

    prompt = args.prompt_template.read_text()
    skip = already_done_ids(args.output)
    todo = df[~df["image_id"].isin(skip)]
    print(f"Generating for {len(todo)} images (skipping {len(df) - len(todo)} already done in this slice; {len(skip)} total in output).")

    sem = asyncio.Semaphore(CONCURRENCY)
    tasks = [
        generate_one(client, args.model, prompt,
                     int(row["image_id"]), row["original_path"], sem)
        for _, row in todo.iterrows()
    ]

    start = time.time()
    n_ok, n_fail, n_blocked = 0, 0, 0
    for coro in asyncio.as_completed(tasks):
        try:
            row = await coro
            jsonl_append(args.output, row)
            n_ok += 1
        except BlockedResponseError as be:
            n_blocked += 1
            jsonl_append(args.failures, {
                "image_id": be.image_id,
                "reason": "blocked_by_safety",
                "finish_reason": be.finish_reason,
                "model": args.model,
            })
            print(f"  blocked: image {be.image_id} (finish_reason={be.finish_reason})",
                  file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print(f"  fail: {e}", file=sys.stderr)
        if (n_ok + n_fail + n_blocked) % 25 == 0:
            elapsed = time.time() - start
            print(f"  [{n_ok + n_fail + n_blocked}/{len(tasks)}] "
                  f"ok={n_ok} blocked={n_blocked} fail={n_fail} "
                  f"elapsed={elapsed:.0f}s")
    print(f"Done. ok={n_ok} blocked={n_blocked} fail={n_fail} "
          f"elapsed={time.time() - start:.0f}s.")


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
