#!/usr/bin/env python3
"""Standalone VLM-baseline: generate N prompts per image and select the best
prompt independently under each of several similarity metrics.

Modes (exactly one input):
  --input-images IMG [IMG ...]   process one or more images
  --image-list FILE              process a newline-delimited list of image paths
  --from-existing RUN_DIR        re-derive per-metric outputs from an existing run
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from utils.cli_args import (  # noqa: E402
    DIFFUSION_MODEL_CHOICES,
    SIMILARITY_MODEL_CHOICES,
    VLM_MODEL_CHOICES,
    add_diffusion_args,
)

DEFAULT_METRICS = ["dreamsim", "clip-cosine", "blip-cosine", "openclip-siglip"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    src = parser.add_argument_group("input (choose one)")
    src.add_argument("--input-images", nargs="+", help="One or more image paths")
    src.add_argument("--image-list", help="Text file with one image path per line")
    src.add_argument("--from-existing", help="Existing run dir to re-aggregate")

    parser.add_argument(
        "--output-dir", default="./output_baseline", help="Output directory"
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        choices=[c for c in SIMILARITY_MODEL_CHOICES if c != "vlm-score"],
        help="Similarity metrics; first is the nominal primary for legacy fields",
    )
    parser.add_argument(
        "--num-prompts", type=int, default=60, help="Prompts generated per image"
    )
    parser.add_argument(
        "--eval-seeds", type=int, default=3, help="Seeds per prompt for scoring"
    )
    parser.add_argument("--vlm-model", default="qwen-3-vl", choices=VLM_MODEL_CHOICES)
    parser.add_argument(
        "--diffusion-model", default="flux-klein", choices=DIFFUSION_MODEL_CHOICES
    )
    parser.add_argument("--template-mode", default="structured")

    images = parser.add_mutually_exclusive_group()
    images.add_argument(
        "--save-images", dest="save_images", action="store_true", default=True
    )
    images.add_argument("--no-save-images", dest="save_images", action="store_false")

    parser.add_argument(
        "--in-place",
        action="store_true",
        help="(--from-existing) inject per_metric into each results.json",
    )
    parser.add_argument("--start", type=int, default=0, help="Batch start index")
    parser.add_argument("--end", type=int, default=None, help="Batch end index")
    parser.add_argument("--seed", type=int, default=42)

    add_diffusion_args(parser)
    return parser


def _read_image_list(path: str, start: int, end):
    with open(path) as f:
        paths = [line.strip() for line in f if line.strip()]
    return paths[start:end] if end is not None else paths[start:]


def dispatch(args, *, pipeline_factory=None, aggregate_fn=None) -> int:
    """Route to the selected mode. Returns number of images processed."""
    modes = [bool(args.input_images), bool(args.image_list), bool(args.from_existing)]
    if sum(modes) != 1:
        print("ERROR: pass exactly one of --input-images / --image-list / --from-existing")
        raise SystemExit(2)

    if args.from_existing:
        if aggregate_fn is None:
            from baseline.aggregate import reaggregate_run as aggregate_fn
        return aggregate_fn(
            args.from_existing,
            list(args.metrics),
            args.output_dir,
            in_place=args.in_place,
        )

    if pipeline_factory is None:
        from baseline.pipeline import BaselinePipeline

        pipeline_factory = BaselinePipeline.from_args
    pipeline = pipeline_factory(args)

    if args.image_list:
        image_paths = _read_image_list(args.image_list, args.start, args.end)
    else:
        image_paths = list(args.input_images)

    records = pipeline.process_batch(image_paths, args.output_dir, start=args.start)
    return len(records)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    import random

    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    n = dispatch(args)
    print(f"Done: {n} images.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
