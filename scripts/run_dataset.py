#!/usr/bin/env python3
"""
Batch process a dataset through evolutionary prompt inversion
Processes images through the evo_pipeline.py script or direct function calls
"""

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import wandb
from utils.batch_stats import compute_stats as _compute_stats
from utils.batch_stats import detect_dataset as _detect_dataset
from utils.cli_args import (
    add_auxiliary_similarity_args,
    add_diffusion_args,
    add_logging_args,
    add_memory_args,
    add_model_args,
    add_wandb_args,
)


def _parse_float_or_none(value: str) -> Optional[float]:
    """Parse a string to float, returning None for empty strings.

    Args:
        value: String value to parse

    Returns:
        Float value or None if empty/invalid
    """
    if not value or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def run_single_image_subprocess(
    image_path: str,
    image_id: int,
    base_output_dir: Path,
    args: argparse.Namespace,
    env: dict,
) -> Optional[Dict]:
    """Execute evo_pipeline.py for a single image via subprocess.

    Args:
        image_path: Path to the image to process
        image_id: Sequential image identifier
        base_output_dir: Base output directory for all images
        args: Command-line arguments
        env: Environment variables for subprocess

    Returns:
        Dictionary with results or None on failure
    """
    # Create unique output directory for this image
    # evo_pipeline will create image_000/ inside this,
    # so we structure it to avoid nesting
    image_output_dir = base_output_dir / f"batch_image_{image_id:03d}"

    # Build command for evo_pipeline.py
    cmd = [
        sys.executable,  # Use same Python interpreter
        "src/evo_pipeline.py",
        "--input-images",
        image_path,
        "--output-dir",
        str(image_output_dir),
        "--evolution-mode",
        args.evolution_mode,
        "--vlm-model",
        args.vlm_model,
        "--diffusion-model",
        args.diffusion_model,
        "--similarity-model",
        args.similarity_model,
        "--population-size",
        str(args.population_size),
        "--num-generations",
        str(args.num_generations),
        "--selection-mode",
        args.selection_mode,
        "--mutation-rate",
        str(args.mutation_rate),
        "--eval-seeds",
        str(args.eval_seeds),
        "--seed",
        str(args.seed + image_id),  # Different seed per image
    ]

    # Add optional diffusion parameters
    if args.num_inference_steps is not None:
        cmd.extend(["--num-inference-steps", str(args.num_inference_steps)])
    if args.guidance_scale is not None:
        cmd.extend(["--guidance-scale", str(args.guidance_scale)])
    if args.width is not None:
        cmd.extend(["--width", str(args.width)])
    if args.height is not None:
        cmd.extend(["--height", str(args.height)])

    # iterative-vlm-specific args
    if args.evolution_mode == "iterative-vlm":
        cmd.extend(["--t-iter", str(getattr(args, "t_iter", 55))])
    if getattr(args, "operator_image_blind", False):
        cmd.append("--operator-image-blind")

    # Add WandB configuration
    if args.wandb_project:
        cmd.extend(["--wandb-project", args.wandb_project])
    if args.wandb_entity:
        cmd.extend(["--wandb-entity", args.wandb_entity])
    if args.wandb_group:
        cmd.extend(["--wandb-group", args.wandb_group])
    if args.wandb_tags:
        cmd.extend(["--wandb-tags"] + args.wandb_tags)
    if args.disable_wandb:
        cmd.append("--disable-wandb")

    # Add conditional logging flags
    if args.log_images:
        cmd.append("--log-images")
    if args.auxiliary_similarity_models:
        cmd.extend(["--auxiliary-similarity-models"] + args.auxiliary_similarity_models)

    # Template mode and thinking tokens
    template_mode = getattr(args, "template_mode", "structured")
    if template_mode != "structured":
        cmd.extend(["--template-mode", template_mode])
    for per_call_arg in ("init_template_mode", "crossover_template_mode", "mutation_template_mode"):
        val = getattr(args, per_call_arg, None)
        if val is not None:
            cli_flag = "--" + per_call_arg.replace("_", "-")
            cmd.extend([cli_flag, val])
    max_thinking_tokens = getattr(args, "max_thinking_tokens", 1024)
    if max_thinking_tokens != 1024:
        cmd.extend(["--max-thinking-tokens", str(max_thinking_tokens)])

    # Run the pipeline
    try:
        _ = subprocess.run(
            cmd,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent.parent,  # Run from project root
        )

        # Parse results from the output directory
        # evo_pipeline creates image_000/ inside the output dir we give it
        results_file = image_output_dir / "image_000" / "results.json"
        if results_file.exists():
            with open(results_file, "r") as f:
                return json.load(f)
        else:
            print(f"WARNING: Results file not found: {results_file}")
            return None

    except subprocess.CalledProcessError as e:
        print(f"Error output:\n{e.stderr}")
        return None


def run_single_image_direct(
    image_path: str,
    image_id: int,
    base_output_dir: Path,
    pipeline,
) -> Optional[Dict]:
    """Execute pipeline directly (reuses loaded models).

    Args:
        image_path: Path to the image to process
        image_id: Sequential image identifier
        base_output_dir: Base output directory for all images
        pipeline: Initialized EvolutionaryPipeline instance

    Returns:
        Dictionary with results or None on failure
    """
    # Create unique output directory for this image
    image_output_dir = base_output_dir / f"batch_image_{image_id:03d}"

    # Update pipeline output directory for this image
    pipeline.output_dir = image_output_dir
    logging_utils = __import__("utils.logging_utils", fromlist=["setup_logging"])
    # Make sure the log file is in the image output directory and that directory exists
    image_output_dir.mkdir(exist_ok=True)
    log_file = image_output_dir / "evolution.log"
    log_file.touch(exist_ok=True)
    pipeline.logger = logging_utils.setup_logging(log_file)

    try:
        # Process the image directly
        result = pipeline.process_single_image(image_path, image_id)
        return result
    except Exception as e:
        print(f"Error processing {image_path}: {str(e)}")
        import traceback

        traceback.print_exc()
        return None


def parse_result_for_csv(result: Dict, processing_time: float) -> Dict:
    """Extract relevant fields from result JSON for CSV row.

    Args:
        result: Result dictionary from evo_pipeline
        processing_time: Time taken to process this image

    Returns:
        Dictionary with CSV columns
    """
    row = {
        "image_id": result.get("image_id", ""),
        "image_path": result.get("image_path", ""),
        "evolution_mode": result.get("evolution_mode", ""),
        "population_size": result.get("population_size", ""),
        "num_generations": result.get("num_generations", ""),
        "eval_seeds": result.get("eval_seeds", ""),
        "processing_time_seconds": f"{processing_time:.2f}",
        "cache_hits": result.get("cache_hits", ""),
    }

    # Handle different modes
    if result.get("evolution_mode") == "none":
        # Baseline mode
        row["best_prompt"] = result.get("best_prompt", "")
        row["best_fitness"] = f"{result.get('best_fitness', 0):.6f}"
        row["best_fitness_model"] = result.get("best_fitness_model", "")
        row["initial_best_fitness"] = ""
        row["improvement"] = ""
        row["improvement_pct"] = ""
    else:
        # Evolution mode (ga)
        row["best_prompt"] = result.get("best_prompt", "")
        row["best_fitness"] = f"{result.get('best_fitness', 0):.6f}"
        row["best_fitness_model"] = result.get("best_fitness_model", "")

        # Get initial fitness from history
        history = result.get("history", {})
        has_fitness = (
            history and "best_fitness" in history and len(history["best_fitness"]) > 0
        )
        if has_fitness:
            initial_fitness = history["best_fitness"][0]
            final_fitness = result.get("best_fitness", 0)
            improvement = final_fitness - initial_fitness
            if initial_fitness > 0:
                improvement_pct = improvement / initial_fitness * 100
            else:
                improvement_pct = 0

            row["initial_best_fitness"] = f"{initial_fitness:.6f}"
            row["improvement"] = f"{improvement:.6f}"
            row["improvement_pct"] = f"{improvement_pct:.2f}"
        else:
            row["initial_best_fitness"] = ""
            row["improvement"] = ""
            row["improvement_pct"] = ""

    # Dataset detection from image path
    row["dataset"] = _detect_dataset(result.get("image_path", ""))

    # Add auxiliary scores (dynamic — includes all auxiliary calculators)
    best_aux_scores = result.get("best_auxiliary_scores", {})
    for model_name, score in best_aux_scores.items():
        col = f"aux_{model_name.replace('-', '_')}"
        row[col] = f"{score:.6f}" if score else ""

    return row


def generate_csv(
    results: List[Dict],
    csv_path: Path,
) -> None:
    """Generate CSV file with all results.

    Args:
        results: List of result dictionaries
        csv_path: Path to output CSV file
    """
    if not results:
        print("No results to write to CSV")
        return

    # Collect all aux_* columns across all results (preserves order of first appearance)
    aux_columns = list(
        dict.fromkeys(
            key for row in results for key in row if key.startswith("aux_")
        )
    )

    # Define CSV columns in order
    columns = [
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
        *aux_columns,
        "processing_time_seconds",
        "cache_hits",
    ]

    # Write CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n✓ CSV file written: {csv_path}")


def calculate_batch_statistics(
    csv_results: List[Dict],
    args: argparse.Namespace,
    total_time: float,
    successful: int,
    failed: int,
) -> Dict:
    """Calculate aggregated batch statistics from CSV results.

    Args:
        csv_results: List of CSV row dictionaries from parse_result_for_csv
        args: Command-line arguments for metadata
        total_time: Total processing time in seconds
        successful: Number of successfully processed images
        failed: Number of failed images

    Returns:
        Dictionary with batch-level statistics
    """
    # Extract values from CSV results (parsing from string format)
    initial_fitness_values = []
    final_fitness_values = []
    improvement_pct_values = []

    aux_values: Dict[str, List[float]] = {}  # col_name -> list of values

    total_cache_hits = 0

    for row in csv_results:
        # Primary similarity
        initial_fitness = _parse_float_or_none(row.get("initial_best_fitness", ""))
        final_fitness = _parse_float_or_none(row.get("best_fitness", ""))
        improvement_pct = _parse_float_or_none(row.get("improvement_pct", ""))

        if initial_fitness is not None:
            initial_fitness_values.append(initial_fitness)
        if final_fitness is not None:
            final_fitness_values.append(final_fitness)
        if improvement_pct is not None:
            improvement_pct_values.append(improvement_pct)

        # Auxiliary similarity (dynamic — all aux_* columns)
        for key, val in row.items():
            if key.startswith("aux_"):
                parsed = _parse_float_or_none(val)
                if parsed is not None:
                    aux_values.setdefault(key, []).append(parsed)

        # Cache hits
        cache_hits = _parse_float_or_none(row.get("cache_hits", ""))
        if cache_hits is not None:
            total_cache_hits += int(cache_hits)

    # Build statistics dictionary
    stats = {
        "batch_info": {
            "total_images": successful + failed,
            "successful_images": successful,
            "failed_images": failed,
            "evolution_mode": args.evolution_mode,
            "primary_similarity_model": args.similarity_model,
            "auxiliary_similarity_models": args.auxiliary_similarity_models or [],
        },
        "primary_similarity": {
            "initial_best": _compute_stats(initial_fitness_values),
            "final_best": _compute_stats(final_fitness_values),
            "improvement_pct": _compute_stats(improvement_pct_values),
        },
        "auxiliary_similarity": {},
        "processing": {
            "total_time_seconds": round(total_time, 2),
            "avg_time_per_image_seconds": (
                round(total_time / successful, 2) if successful > 0 else None
            ),
            "total_cache_hits": total_cache_hits,
        },
    }

    # Add auxiliary similarity statistics (dynamic — all aux_* columns)
    for col_name, values in aux_values.items():
        # Convert column name back to model name: aux_clip_cosine -> clip-cosine
        model_name = col_name.removeprefix("aux_").replace("_", "-")
        stats["auxiliary_similarity"][model_name] = {
            "final_best": _compute_stats(values),
        }

    return stats


def generate_batch_statistics_json(
    csv_results: List[Dict],
    json_path: Path,
    args: argparse.Namespace,
    total_time: float,
    successful: int,
    failed: int,
) -> None:
    """Generate batch statistics JSON file.

    Args:
        csv_results: List of CSV row dictionaries
        json_path: Path to output JSON file
        args: Command-line arguments for metadata
        total_time: Total processing time in seconds
        successful: Number of successfully processed images
        failed: Number of failed images
    """
    if not csv_results:
        print("No results to generate batch statistics")
        return

    stats = calculate_batch_statistics(
        csv_results=csv_results,
        args=args,
        total_time=total_time,
        successful=successful,
        failed=failed,
    )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"✓ Batch statistics JSON written: {json_path}")


def process_dataset(args: argparse.Namespace):
    """Process all images in a dataset.

    Args:
        args: Command-line arguments
    """
    # Read image paths
    with open(args.image_list, "r") as f:
        image_paths = [line.strip() for line in f if line.strip()]

    # Apply start/end indices
    if args.end is not None:
        image_paths = image_paths[args.start : args.end]
    else:
        image_paths = image_paths[args.start :]

    # Setup output directory
    base_output_dir = Path(args.output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = base_output_dir / args.csv_file

    # Determine GPU info
    if args.gpu is not None:
        gpu_info = f"{args.gpu} (from --gpu argument)"
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        cuda_devices = os.environ["CUDA_VISIBLE_DEVICES"]
        gpu_info = f"{cuda_devices} (from CUDA_VISIBLE_DEVICES)"
    else:
        gpu_info = "default (not specified)"

    # Determine processing mode
    if args.use_subprocess:
        mode = "subprocess"
    else:
        mode = "direct (reusing models)"

    # Print header
    print("\n" + "=" * 60)
    print("Prompt Inversion Batch Processing")
    print("=" * 60)
    print(f"Processing Mode: {mode}")
    print(f"Evolution Mode: {args.evolution_mode}")
    print(f"Images: {len(image_paths)} (from {args.image_list})")
    print(f"GPU: {gpu_info}")
    print(f"Output Directory: {base_output_dir}")
    print(f"Results CSV: {csv_path}")
    print("=" * 60 + "\n")

    # Setup environment
    env = os.environ.copy()
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    # Initialize pipeline once for direct mode
    pipeline = None
    if not args.use_subprocess:
        print("Initializing models (one-time overhead)...")
        print("=" * 60)

        # Set random seeds
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        # Add src to path for direct imports
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from evo_pipeline import EvolutionaryPipeline

        # Create a temporary args namespace for pipeline init
        # Using a temporary directory that we'll override per image
        temp_output = base_output_dir / ".temp_init"
        temp_output.mkdir(exist_ok=True)

        pipeline_args = argparse.Namespace(**vars(args))
        pipeline_args.input_images = []  # Will be set per image
        pipeline_args.output_dir = str(temp_output)

        pipeline = EvolutionaryPipeline(pipeline_args)
        print("✓ Models loaded successfully!")
        print("=" * 60 + "\n")

    # Process images
    successful = 0
    skipped = 0
    failed = 0
    total_time = 0
    csv_results = []
    last_wandb_run_name = None

    for idx, img_path in enumerate(image_paths, start=args.start):
        print("\n" + "=" * 60)
        img_num = idx + 1
        total = len(image_paths) + args.start
        print(f"[{img_num}/{total}] Processing: {img_path}")
        print("=" * 60 + "\n")

        # Skip already-processed images (enables safe restarts / SLURM requeue)
        image_output_dir = base_output_dir / f"batch_image_{idx:03d}"
        results_file = image_output_dir / f"image_{idx:03d}" / "results.json"
        if results_file.exists():
            print(f"SKIP: Already processed (found {results_file})")
            # Load existing result for CSV aggregation
            try:
                with open(results_file, "r") as f:
                    result = json.load(f)
                result["image_id"] = idx
                skipped_time = result.get("processing_time", 0.0)
                csv_row = parse_result_for_csv(result, skipped_time)
                csv_results.append(csv_row)
                total_time += skipped_time
                successful += 1
                skipped += 1
            except Exception as e:
                print(f"WARNING: Could not load existing result: {e}")
                failed += 1
            continue

        # Verify image exists
        if not os.path.exists(img_path):
            print(f"WARNING: Image not found: {img_path}")
            failed += 1
            continue

        # Process the image
        start_time = time.time()
        try:
            if args.use_subprocess:
                result = run_single_image_subprocess(
                    image_path=img_path,
                    image_id=idx,
                    base_output_dir=base_output_dir,
                    args=args,
                    env=env,
                )
            else:
                result = run_single_image_direct(
                    image_path=img_path,
                    image_id=idx,
                    base_output_dir=base_output_dir,
                    pipeline=pipeline,
                )

            elapsed = time.time() - start_time

            if result is not None:
                total_time += elapsed
                successful += 1

                # Persist processing_time to results.json so skipped re-runs can recover it
                result["processing_time"] = round(elapsed, 2)
                results_file_path = (
                    base_output_dir / f"batch_image_{idx:03d}" / f"image_{idx:03d}" / "results.json"
                )
                if results_file_path.exists():
                    with open(results_file_path, "w") as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)

                # Parse for CSV (override image_id with batch index)
                result["image_id"] = idx
                csv_row = parse_result_for_csv(result, elapsed)
                csv_results.append(csv_row)

                # Track wandb run name if available
                # Extract from output_dir in result
                output_dir = result.get("output_dir", "")
                if output_dir:
                    last_wandb_run_name = Path(output_dir).name

                print(f"\n✓ Success (took {elapsed:.1f}s)")
                print(f"Progress: {successful} successful, {failed} failed")
                if successful > 0:
                    avg_time = total_time / successful
                    print(f"Average time: {avg_time:.1f}s per image")
            else:
                elapsed = time.time() - start_time
                print(f"\n✗ Failed to get results ({elapsed:.1f}s)")
                failed += 1

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"\n✗ Error processing {img_path} ({elapsed:.1f}s)")
            print(f"Error: {str(e)}")
            import traceback

            traceback.print_exc()
            failed += 1
            continue

    # Generate CSV
    print("\n" + "=" * 60)
    print("Generating Results CSV")
    print("=" * 60)
    generate_csv(csv_results, csv_path)

    # Generate batch statistics JSON (overall)
    json_path = base_output_dir / "batch_statistics.json"
    generate_batch_statistics_json(
        csv_results=csv_results,
        json_path=json_path,
        args=args,
        total_time=total_time,
        successful=successful,
        failed=failed,
    )

    # Generate per-dataset CSVs and batch statistics
    datasets: Dict[str, List[Dict]] = {}
    for row in csv_results:
        ds = row.get("dataset", "unknown")
        datasets.setdefault(ds, []).append(row)

    if len(datasets) > 1 or (len(datasets) == 1 and "unknown" not in datasets):
        print("\n" + "=" * 60)
        print("Generating Per-Dataset Statistics")
        print("=" * 60)
        for ds_name, ds_rows in sorted(datasets.items()):
            # Per-dataset CSV
            ds_csv_path = base_output_dir / f"results_{ds_name}.csv"
            generate_csv(ds_rows, ds_csv_path)

            # Per-dataset batch statistics
            ds_time = sum(
                float(r.get("processing_time_seconds", 0)) for r in ds_rows
            )
            ds_json_path = base_output_dir / f"batch_statistics_{ds_name}.json"
            generate_batch_statistics_json(
                csv_results=ds_rows,
                json_path=ds_json_path,
                args=args,
                total_time=ds_time,
                successful=len(ds_rows),
                failed=0,
            )

    # Print final summary
    print("\n" + "=" * 60)
    print("BATCH PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total images: {len(image_paths)}")
    print(f"Successful: {successful} ({skipped} skipped, {successful - skipped} new)")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time / 3600:.2f} hours")
    newly_processed = successful - skipped
    if newly_processed > 0:
        print(f"Average: {total_time / newly_processed:.1f}s per image (new only)")
    print("=" * 60 + "\n")

    # Upload CSV and batch statistics to WandB if enabled
    if successful > 0 and not args.disable_wandb and csv_path.exists():
        upload_artifacts_to_wandb(
            csv_path=csv_path,
            json_path=json_path,
            wandb_project=args.wandb_project,
            wandb_group=args.wandb_group,
            last_wandb_run_name=last_wandb_run_name,
        )


def upload_artifacts_to_wandb(
    csv_path: Path,
    json_path: Path,
    wandb_project: str,
    wandb_group: Optional[str],
    last_wandb_run_name: Optional[str],
) -> None:
    """Upload CSV and batch statistics JSON to WandB.

    Args:
        csv_path: Path to CSV file
        json_path: Path to batch statistics JSON file
        wandb_project: WandB project name
        wandb_group: WandB group name
        last_wandb_run_name: Name of the last WandB run
    """
    if not last_wandb_run_name:
        print("No WandB run name available, skipping artifact upload")
        return

    print("\n" + "=" * 60)
    print("Uploading Artifacts to Weights & Biases")
    print("=" * 60)
    print(f"WandB Project: {wandb_project}")
    if wandb_group:
        print(f"WandB Group: {wandb_group}")
    print(f"CSV File: {csv_path}")
    print(f"Batch Statistics JSON: {json_path}")

    try:
        # Try to find and resume the last run
        # Note: This is a best-effort approach
        # We'll create a summary run for the batch
        run = wandb.init(
            project=wandb_project,
            name=f"batch_summary_{csv_path.stem}",
            group=wandb_group,
            job_type="batch_summary",
            tags=["batch_processing", "summary"],
        )

        # Upload the CSV and JSON files as an artifact
        artifact = wandb.Artifact(
            name=f"results_{csv_path.stem}",
            type="dataset",
        )
        artifact.add_file(str(csv_path))
        if json_path.exists():
            artifact.add_file(str(json_path))
        run.log_artifact(artifact)

        # Also save files as regular files
        wandb.save(str(csv_path), base_path=str(csv_path.parent))
        if json_path.exists():
            wandb.save(str(json_path), base_path=str(json_path.parent))

        print(f"✓ Successfully uploaded {csv_path.name} to WandB")
        if json_path.exists():
            print(f"✓ Successfully uploaded {json_path.name} to WandB")

        wandb.finish()

    except Exception as e:
        print(f"✗ Error uploading artifacts to WandB: {e}")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=("Batch process images through evolutionary prompt inversion"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images in baseline mode (direct, fast)
  python scripts/run_dataset.py --image-list images.txt \\
      --evolution-mode none --output-dir output_baseline \\
      --population-size 20

  # Process with genetic algorithm (subprocess mode for robustness)
  python scripts/run_dataset.py --image-list images.txt \\
      --evolution-mode ga --output-dir output_ga \\
      --population-size 10 --num-generations 5 --use-subprocess

  # Process first 10 images on GPU 1 (direct mode, faster)
  python scripts/run_dataset.py --image-list images.txt \\
      --evolution-mode ga --output-dir output_ga --gpu 1 --end 10

  # Resume from image 50
  python scripts/run_dataset.py --image-list images.txt \\
      --evolution-mode ga --output-dir output_ga --start 50
        """,
    )

    # Required arguments
    parser.add_argument(
        "--image-list",
        required=True,
        help="Text file with one image path per line",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output_batch",
        help=("Output directory for results (default: ./output_batch)"),
    )

    # Evolution configuration
    parser.add_argument(
        "--evolution-mode",
        type=str,
        default="ga",
        choices=["none", "ga", "iterative-vlm"],
        help=(
            "Evolution mode: none (baseline), ga (genetic algorithm), "
            "iterative-vlm (compute-matched single-trajectory baseline) (default: ga)"
        ),
    )
    parser.add_argument(
        "--operator-image-blind",
        action="store_true",
        default=False,
        help="GA/iterative-vlm operators run text-only (no target image). "
             "Init still uses the image. Used for the image-conditioning ablation.",
    )
    parser.add_argument(
        "--t-iter",
        type=int,
        default=55,
        help="Refinement rounds for --evolution-mode iterative-vlm (default: 55).",
    )

    # Model selection
    add_model_args(parser)
    add_auxiliary_similarity_args(parser)

    # Evolution parameters
    parser.add_argument(
        "--population-size",
        type=int,
        default=10,
        help="Number of prompts in population (default: 10)",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=5,
        help="Number of evolution iterations (default: 5)",
    )
    parser.add_argument(
        "--selection-mode",
        type=str,
        default="tournament",
        choices=["tournament", "roulette"],
        help="Parent selection strategy for GA (default: tournament)",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.1,
        help="Probability of mutation after crossover in GA (default: 0.1)",
    )
    parser.add_argument(
        "--eval-seeds",
        type=int,
        default=3,
        help=("Number of seeds per prompt for fitness evaluation (default: 3)"),
    )

    # Diffusion parameters
    add_diffusion_args(parser)

    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility (default: 42)",
    )

    # WandB configuration
    add_wandb_args(parser)

    # Conditional logging flags
    add_logging_args(parser)

    # Batch processing
    parser.add_argument(
        "--start",
        type=int,
        default=0,
        help="Start index (default: 0)",
    )
    parser.add_argument(
        "--end",
        type=int,
        default=None,
        help="End index (default: process all)",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="GPU ID (default: use CUDA_VISIBLE_DEVICES or default)",
    )
    parser.add_argument(
        "--csv-file",
        type=str,
        default="results.csv",
        help="Name of CSV file (default: results.csv)",
    )
    parser.add_argument(
        "--use-subprocess",
        action="store_true",
        help=(
            "Use subprocess mode (slower but more robust, loads models for each image)"
        ),
    )
    # Memory Management
    add_memory_args(parser)

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.image_list):
        print(f"Error: Image list file not found: {args.image_list}")
        sys.exit(1)

    process_dataset(args)
