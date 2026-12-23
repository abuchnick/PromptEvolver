#!/usr/bin/env python3
"""Stage 06: VQA accuracy, pairwise win rate and significance tests.

Writes per_image.csv, per_dataset.csv and summary.json.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

from lib.io_utils import jsonl_read
from lib.stats import bootstrap_ci_mean, paired_wilcoxon, wilson_ci


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("output_finegrained"),
                   help="Folder with manifest.csv, answers.jsonl and judgments.jsonl.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.dir / "manifest.csv")
    answers = jsonl_read(args.dir / "answers.jsonl")
    judgments = jsonl_read(args.dir / "judgments.jsonl")

    tiers = Counter(a["resolution_tier"] for r in answers for a in r["answers"])
    if tiers["pending"]:
        raise SystemExit(f"{tiers['pending']} answers are unresolved. Run Stage 04 first.")

    # Mean accuracy per image and method, over the three generated images.
    accuracy = (pd.DataFrame(answers)
                .groupby(["image_id", "method"])["accuracy"].mean().unstack()
                .rename(columns=lambda c: f"{c}_vqa_accuracy").dropna())
    # A tie counts as half a win here; ties are left out of the overall win rate.
    votes = pd.DataFrame([
        {"image_id": r["image_id"],
         "ga_judge_winrate": 0.5 if r["ga_won"] is None else float(r["ga_won"])}
        for r in judgments])
    per_image = (manifest[["image_id", "dataset"]]
                 .merge(accuracy, left_on="image_id", right_index=True)
                 .merge(votes.groupby("image_id").mean(), left_on="image_id",
                        right_index=True, how="left"))
    per_image.to_csv(args.dir / "per_image.csv", index=False)
    (per_image.drop(columns="image_id").groupby("dataset").mean().reset_index()
     .to_csv(args.dir / "per_dataset.csv", index=False))

    ga = per_image["ga_vqa_accuracy"].to_numpy()
    baseline = per_image["baseline_vqa_accuracy"].to_numpy()
    statistic, p_value, effect = paired_wilcoxon(ga, baseline)
    decided = [r for r in judgments if r["ga_won"] is not None]
    wins, n = sum(r["ga_won"] for r in decided), len(decided)

    summary = {
        "vqa": {
            "n_images": len(per_image),
            "ga_accuracy": float(ga.mean()),
            "ga_ci_95": bootstrap_ci_mean(ga, rng=42),
            "baseline_accuracy": float(baseline.mean()),
            "baseline_ci_95": bootstrap_ci_mean(baseline, rng=42),
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
            "rank_biserial_effect": effect,
        },
        "pairwise_judge": {
            "n_decided": n,
            "ga_wins": wins,
            "win_rate": wins / n if n else None,
            "wilson_ci_95": wilson_ci(wins, n),
            "p_value": float(binomtest(wins, n, p=0.5).pvalue) if n else None,
        },
        "answers_resolved_by": dict(tiers),
    }
    (args.dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
