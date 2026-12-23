#!/usr/bin/env python3
"""Stage 01: list the images to compare, one row per target image.

Joins a PromptEvolver run (`scripts/run_dataset.py --evolution-mode ga`) with a
VLM-Baseline run (`scripts/run_baseline.py`) on the same image list. For the
baseline we use the images of the prompt selected by `--metric`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

SEEDS = (0, 1, 2)
IMAGE_FOLDERS = {"images", "val2017", "train2017"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ga-run", type=Path, required=True)
    p.add_argument("--baseline-run", type=Path, required=True)
    p.add_argument("--metric", default="clip-cosine",
                   help="Metric that selected the baseline prompt.")
    p.add_argument("--output", type=Path, default=Path("output_finegrained/manifest.csv"))
    return p.parse_args()


def image_dirs(run: Path) -> dict[int, Path]:
    """Map image id to its output folder, for single and chunked runs."""
    found = {}
    for results in sorted(run.glob("**/batch_image_*/image_*/results.json")):
        match = re.fullmatch(r"batch_image_(\d+)", results.parent.parent.name)
        if match:
            found[int(match.group(1))] = results.parent
    return found


def dataset_name(image_path: str) -> str:
    """<dataset>/images/x.png -> <dataset>."""
    parent = Path(image_path).parent
    return parent.parent.name if parent.name in IMAGE_FOLDERS else parent.name


def main() -> None:
    args = parse_args()
    ga, baseline = image_dirs(args.ga_run), image_dirs(args.baseline_run)
    rows = []
    for image_id in sorted(set(ga) & set(baseline)):
        image_path = json.loads((ga[image_id] / "results.json").read_text())["image_path"]
        row = {"image_id": image_id, "dataset": dataset_name(image_path),
               "original_path": str(ga[image_id] / "original.png")}
        for s in SEEDS:
            row[f"ga_seed_{s}"] = str(ga[image_id] / "evolved" / f"generated_{s:02d}.png")
            row[f"baseline_seed_{s}"] = str(
                baseline[image_id] / "baseline" / args.metric / f"generated_{s:02d}.png")
        rows.append(row)
    if not rows:
        raise SystemExit("No image appears in both runs.")

    missing = [p for r in rows for k, p in r.items()
               if ("seed_" in k or k == "original_path") and not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images are missing, for example {missing[0]}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
