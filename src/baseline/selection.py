"""Pure logic for per-metric baseline selection and output formatting.

Import-light (numpy/pathlib/json only). No torch/transformers imports so this
module is unit-testable without a GPU.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from utils.batch_stats import compute_stats, detect_dataset

# Canonical metric name -> ordered aliases that may appear as keys in
# all_similarity_scores. The first alias present in a score dict wins.
METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
    "dreamsim": ("dreamsim",),
    "clip-cosine": ("clip-cosine",),
    "clip-clip-score": ("clip-clip-score",),
    "blip-cosine": ("blip-cosine",),
    "blip-itm": ("blip-itm",),
    "openclip": ("openclip-ViT-g-14-laion2b_s12b_b42k", "openclip"),
    "openclip-siglip": ("openclip-ViT-SO400M-14-SigLIP-384-webli", "openclip-siglip"),
}


def canonical_aliases(metric: str) -> Tuple[str, ...]:
    """Return acceptable storage-key aliases for a canonical metric name."""
    return METRIC_ALIASES.get(metric, (metric,))


def score_for(cap_scores: Dict[str, float], metric: str) -> Optional[float]:
    """Return the score for `metric` from a single caption's score dict, or None."""
    for alias in canonical_aliases(metric):
        val = cap_scores.get(alias)
        if val is not None:
            return val
    return None


def storage_key(matrix: Dict[str, Dict[str, float]], metric: str) -> str:
    """Return the alias actually used as a key for `metric` in the matrix.

    Falls back to the first canonical alias when the metric is absent.
    """
    aliases = canonical_aliases(metric)
    for cap_scores in matrix.values():
        for alias in aliases:
            if alias in cap_scores:
                return alias
    return aliases[0]


def select_per_metric(
    captions: List[str],
    matrix: Dict[str, Dict[str, float]],
    metrics: List[str],
) -> Dict[str, Dict[str, object]]:
    """Pick the best caption independently under each metric.

    Args:
        captions: ordered list of caption strings (defines tie-break + index).
        matrix: caption -> {storage_key: score}.
        metrics: canonical metric names to select for.

    Returns:
        {metric: {"best_prompt", "best_score", "best_idx"}}; fields are None
        when no caption has a score for that metric.
    """
    out: Dict[str, Dict[str, object]] = {}
    for metric in metrics:
        best_idx: Optional[int] = None
        best_prompt: Optional[str] = None
        best_score: Optional[float] = None
        for idx, cap in enumerate(captions):
            s = score_for(matrix.get(cap, {}), metric)
            if s is None:
                continue
            if best_score is None or s > best_score:
                best_score, best_prompt, best_idx = s, cap, idx
        out[metric] = {
            "best_prompt": best_prompt,
            "best_score": best_score,
            "best_idx": best_idx,
        }
    return out


# --------------------------------------------------------------------------
# Record + CSV builders
# --------------------------------------------------------------------------

LEGACY_COLS: List[str] = [
    "image_id",
    "image_path",
    "dataset",
    "evolution_mode",
    "best_prompt",
    "best_fitness",
    "best_fitness_model",
    "initial_best_fitness",
    "improvement",
    "improvement_pct",
    "num_generations",
    "population_size",
    "eval_seeds",
]


def _col(metric: str) -> str:
    """Canonical metric name normalized for use in a column name."""
    return metric.replace("-", "_")


def _fmt(value: Optional[float]) -> str:
    """Format a score for CSV (empty string for None)."""
    return "" if value is None else f"{value:.6f}"


def build_image_record(
    *,
    image_id,
    image_path: str,
    captions: List[str],
    matrix: Dict[str, Dict[str, float]],
    metrics: List[str],
    per_metric: Dict[str, Dict[str, object]],
    num_prompts: int,
    eval_seeds: int,
    cache_hits: int = 0,
    unique_prompts: Optional[int] = None,
    output_dir: Optional[str] = None,
    per_metric_images: Optional[Dict[str, List[str]]] = None,
) -> Dict:
    """Build the per-image results.json record (compatible superset schema)."""
    primary = metrics[0]
    images = per_metric_images or {}
    record = {
        "image_id": image_id,
        "image_path": image_path,
        "evolution_mode": "none",
        "metrics": list(metrics),
        "num_prompts": num_prompts,
        "population_size": num_prompts,  # legacy alias
        "eval_seeds": eval_seeds,
        "all_captions": list(captions),
        "all_similarity_scores": matrix,
        "all_fitness": [score_for(matrix.get(c, {}), primary) for c in captions],
        "all_fitness_model": primary,
        "best_fitness_model": primary,
        "best_caption": per_metric[primary]["best_prompt"],
        "best_fitness": per_metric[primary]["best_score"],
        "best_auxiliary_scores": {
            storage_key(matrix, m): per_metric[m]["best_score"] for m in metrics[1:]
        },
        "per_metric": {
            m: {
                "best_prompt": per_metric[m]["best_prompt"],
                "best_score": per_metric[m]["best_score"],
                "best_idx": per_metric[m]["best_idx"],
                "images": images.get(m, []),
            }
            for m in metrics
        },
        "cache_hits": cache_hits,
        "unique_prompts_evaluated": (
            unique_prompts if unique_prompts is not None else len(set(captions))
        ),
    }
    if output_dir is not None:
        record["output_dir"] = str(output_dir)
    return record


def csv_fieldnames(metrics: List[str], aux_keys: Dict[str, str]) -> List[str]:
    """Deterministic CSV column order: legacy + aux_<model_name> + per-metric + tail."""
    cols = list(LEGACY_COLS)
    for m in metrics[1:]:
        cols.append("aux_" + aux_keys[m].replace("-", "_"))
    for m in metrics:
        cols.append(f"{_col(m)}_best_score")
        cols.append(f"{_col(m)}_best_prompt")
    cols += ["processing_time_seconds", "cache_hits"]
    return cols


def build_csv_row(record: Dict, processing_time: Optional[float] = None) -> Dict:
    """Build one CSV row dict from a per-image record."""
    metrics = record["metrics"]
    matrix = record["all_similarity_scores"]
    pm = record["per_metric"]
    pt = processing_time if processing_time is not None else record.get("processing_time")
    row = {
        "image_id": record.get("image_id", ""),
        "image_path": record.get("image_path", ""),
        "dataset": detect_dataset(record.get("image_path", "")),
        "evolution_mode": "none",
        "best_prompt": record.get("best_caption", "") or "",
        "best_fitness": _fmt(record.get("best_fitness")),
        "best_fitness_model": record.get("best_fitness_model", ""),
        "initial_best_fitness": "",
        "improvement": "",
        "improvement_pct": "",
        "num_generations": "",
        "population_size": record.get("num_prompts", ""),
        "eval_seeds": record.get("eval_seeds", ""),
        "processing_time_seconds": ("" if pt is None else f"{float(pt):.2f}"),
        "cache_hits": record.get("cache_hits", ""),
    }
    for m in metrics[1:]:
        key = storage_key(matrix, m)
        row["aux_" + key.replace("-", "_")] = _fmt(pm[m]["best_score"])
    for m in metrics:
        row[f"{_col(m)}_best_score"] = _fmt(pm[m]["best_score"])
        row[f"{_col(m)}_best_prompt"] = pm[m]["best_prompt"] or ""
    return row


# --------------------------------------------------------------------------
# Batch statistics + writers
# --------------------------------------------------------------------------


def _per_metric_scores(records: List[Dict], metric: str) -> List[float]:
    return [
        r["per_metric"][metric]["best_score"]
        for r in records
        if r["per_metric"][metric]["best_score"] is not None
    ]


def build_batch_statistics(
    records: List[Dict],
    metrics: List[str],
    *,
    total_time: Optional[float] = None,
    successful: Optional[int] = None,
    failed: int = 0,
) -> Dict:
    """Aggregate per-metric batch statistics (compatible superset)."""
    primary = metrics[0]
    per_metric_stats: Dict[str, Dict] = {}
    for m in metrics:
        scores = _per_metric_scores(records, m)
        st = compute_stats(scores)
        st["n"] = len(scores)
        per_metric_stats[m] = st

    matrix0 = records[0]["all_similarity_scores"] if records else {}
    aux_block = {
        storage_key(matrix0, m): {"final_best": per_metric_stats[m]}
        for m in metrics[1:]
    }
    n_success = successful if successful is not None else len(records)
    return {
        "batch_info": {
            "total_images": n_success + failed,
            "successful_images": n_success,
            "failed_images": failed,
            "evolution_mode": "none",
            "primary_similarity_model": primary,
            "auxiliary_similarity_models": list(metrics[1:]),
            "metrics": list(metrics),
        },
        "primary_similarity": {
            "initial_best": compute_stats([]),
            "final_best": per_metric_stats[primary],
            "improvement_pct": compute_stats([]),
        },
        "auxiliary_similarity": aux_block,
        "per_metric": per_metric_stats,
        "processing": {
            "total_time_seconds": (None if total_time is None else round(total_time, 2)),
            "avg_time_per_image_seconds": (
                round(total_time / n_success, 2)
                if (total_time and n_success)
                else None
            ),
            "total_cache_hits": sum(int(r.get("cache_hits", 0) or 0) for r in records),
        },
    }


def _write_csv(records: List[Dict], path: Path, metrics: List[str]) -> None:
    matrix0 = records[0]["all_similarity_scores"] if records else {}
    aux_keys = {m: storage_key(matrix0, m) for m in metrics}
    fieldnames = csv_fieldnames(metrics, aux_keys)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(build_csv_row(r))


def write_batch_outputs(
    records: List[Dict],
    out_dir,
    metrics: List[str],
    *,
    prefix: str = "results",
    stats_name: str = "batch_statistics.json",
    total_time: Optional[float] = None,
    successful: Optional[int] = None,
    failed: int = 0,
) -> None:
    """Write combined CSV + batch stats, plus per-dataset variants."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not records:
        return

    records = sorted(records, key=lambda r: r.get("image_id", 0))

    _write_csv(records, out_dir / f"{prefix}.csv", metrics)
    stats = build_batch_statistics(
        records, metrics, total_time=total_time, successful=successful, failed=failed
    )
    (out_dir / stats_name).write_text(json.dumps(stats, indent=2, ensure_ascii=False))

    # Per-dataset split
    groups: Dict[str, List[Dict]] = {}
    for r in records:
        ds = detect_dataset(r.get("image_path", ""))
        groups.setdefault(ds, []).append(r)
    if len(groups) > 1 or (len(groups) == 1 and "unknown" not in groups):
        stats_stem = (
            stats_name[: -len(".json")] if stats_name.endswith(".json") else stats_name
        )
        for ds, ds_records in sorted(groups.items()):
            _write_csv(ds_records, out_dir / f"{prefix}_{ds}.csv", metrics)
            ds_stats = build_batch_statistics(
                ds_records, metrics, successful=len(ds_records), failed=0
            )
            (out_dir / f"{stats_stem}_{ds}.json").write_text(
                json.dumps(ds_stats, indent=2, ensure_ascii=False)
            )
