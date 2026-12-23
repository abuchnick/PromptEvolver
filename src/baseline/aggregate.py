"""Re-aggregate existing baseline runs into correct per-metric outputs.

Reads existing per-image results.json files (which already contain the full
caption x metric score matrix) and recomputes the best prompt per metric,
then emits run-level CSV + batch statistics. Non-destructive by default;
`in_place=True` injects a `per_metric` block into each results.json.

Import-light (json/pathlib only). No torch.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from baseline.selection import (
    build_image_record,
    score_for,
    select_per_metric,
    write_batch_outputs,
)


def discover_result_files(run_dir) -> List[Path]:
    """Find per-image results.json under a run dir (chunked or flat layout)."""
    run = Path(run_dir)
    patterns = [
        "chunk_*/batch_image_*/image_*/results.json",
        "batch_image_*/image_*/results.json",
    ]
    for pattern in patterns:
        files = sorted(run.glob(pattern))
        if files:
            return files
    # Fallback: any results.json except already-aggregated run-level files.
    return sorted(p for p in run.glob("**/results.json") if p.parent != run)


def _metrics_present(matrix: Dict[str, Dict[str, float]], metrics: List[str]) -> List[str]:
    """Subset of requested metrics that appear for at least one caption."""
    present = []
    for m in metrics:
        if any(score_for(scores, m) is not None for scores in matrix.values()):
            present.append(m)
    return present


def record_from_results_json(data: Dict, metrics: List[str]) -> Optional[Dict]:
    """Recompute a per-metric record from one existing results.json payload.

    Returns None if `all_similarity_scores` is missing/empty. Metrics absent
    from the matrix are kept in the per_metric block with None fields (so the
    output schema is stable) but excluded from primary selection.
    """
    matrix = data.get("all_similarity_scores") or {}
    if not matrix:
        return None
    captions = data.get("all_captions") or list(matrix.keys())

    present = _metrics_present(matrix, metrics)
    if not present:
        return None
    # Primary = first requested metric that is present; keep requested order.
    ordered = present + [m for m in metrics if m not in present]

    per_metric = select_per_metric(captions, matrix, metrics)
    return build_image_record(
        image_id=data.get("image_id"),
        image_path=data.get("image_path", ""),
        captions=captions,
        matrix=matrix,
        metrics=ordered,
        per_metric=per_metric,
        num_prompts=data.get("num_prompts", data.get("population_size", len(captions))),
        eval_seeds=data.get("eval_seeds", 0),
        cache_hits=data.get("cache_hits", 0),
    )


def reaggregate_run(
    run_dir,
    metrics: List[str],
    out_dir=None,
    *,
    in_place: bool = False,
) -> int:
    """Recompute per-metric outputs for an existing run directory.

    Returns the number of images aggregated.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir is not None else run_dir
    files = discover_result_files(run_dir)

    records: List[Dict] = []
    for path in files:
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            print(f"WARNING: could not read {path}")
            continue
        rec = record_from_results_json(data, metrics)
        if rec is None:
            print(f"WARNING: no usable per-metric scores in {path}")
            continue
        records.append(rec)

        if in_place:
            data["per_metric"] = rec["per_metric"]
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    if not records:
        print("No usable results.json files found; nothing aggregated.")
        return 0

    write_batch_outputs(
        records,
        out_dir,
        metrics,
        prefix="results_per_metric",
        stats_name="batch_statistics_per_metric.json",
        successful=len(records),
    )
    print(f"Aggregated {len(records)} images -> {out_dir}/results_per_metric.csv")
    return len(records)
