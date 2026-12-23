"""Live VLM-baseline pipeline: generate N prompts, score under all metrics,
select best per metric. Reuses the existing PromptEvaluator for one-shot image
generation + caching + multi-metric scoring.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

from baseline.selection import build_image_record, select_per_metric, write_batch_outputs


class BaselinePipeline:
    """Per-metric baseline over a pool of VLM-generated prompts."""

    def __init__(
        self,
        vlm,
        evaluator,
        diffusion,
        metrics: List[str],
        *,
        metric_keys: Dict[str, str],
        num_prompts: int = 60,
        eval_seeds: int = 3,
        save_images: bool = True,
        temperature: float = 0.7,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        logger=None,
    ):
        self.vlm = vlm
        self.evaluator = evaluator
        self.diffusion = diffusion
        self.metrics = list(metrics)
        self.metric_keys = dict(metric_keys)
        self.num_prompts = num_prompts
        self.eval_seeds = eval_seeds
        self.save_images = save_images
        self.temperature = temperature
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.height = height
        self.width = width
        self.logger = logger

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def _save_best_images(
        self, image_output_dir: Path, per_metric: Dict[str, Dict]
    ) -> Dict[str, List[str]]:
        """Render best prompt per metric; dedupe prompts across metrics."""
        baseline_dir = image_output_dir / "baseline"
        rendered: Dict[str, List[str]] = {}  # prompt -> [relpaths]
        out: Dict[str, List[str]] = {}
        for metric in self.metrics:
            prompt = per_metric[metric]["best_prompt"]
            if not prompt:
                out[metric] = []
                continue
            metric_dir = baseline_dir / metric
            metric_dir.mkdir(parents=True, exist_ok=True)
            if prompt not in rendered:
                seeds = [random.randint(0, 2**32 - 1) for _ in range(self.eval_seeds)]
                images = self.diffusion.generate_batch(
                    prompts=[prompt],
                    seeds=seeds,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    height=self.height,
                    width=self.width,
                )
                paths = []
                for i, img in enumerate(images):
                    rel = f"baseline/{metric}/generated_{i:02d}.png"
                    img.save(image_output_dir / rel)
                    paths.append(rel)
                rendered[prompt] = paths
            else:
                # Same prompt already rendered for another metric; copy refs.
                paths = []
                for i, src_rel in enumerate(rendered[prompt]):
                    rel = f"baseline/{metric}/generated_{i:02d}.png"
                    Image.open(image_output_dir / src_rel).save(image_output_dir / rel)
                    paths.append(rel)
            out[metric] = paths
        return out

    def process_image(self, image_path: str, image_id, image_output_dir) -> Dict:
        image_output_dir = Path(image_output_dir)
        image_output_dir.mkdir(parents=True, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        image.save(image_output_dir / "original.png")

        self.evaluator.clear_cache()
        self._log(f"Generating {self.num_prompts} prompts for {image_path}")
        prompts = self.vlm.generate_diffusion_prompts(
            image, num_variants=self.num_prompts, temperature=self.temperature
        )
        # Preserve order, drop exact duplicates (evaluator caches anyway).
        prompts = list(dict.fromkeys(prompts))

        self.evaluator.evaluate_batch(prompts, image)
        matrix = {c: self.evaluator.get_all_similarity_scores(c) for c in prompts}
        per_metric = select_per_metric(prompts, matrix, self.metrics)

        per_metric_images = (
            self._save_best_images(image_output_dir, per_metric)
            if self.save_images
            else None
        )

        record = build_image_record(
            image_id=image_id,
            image_path=image_path,
            captions=prompts,
            matrix=matrix,
            metrics=self.metrics,
            per_metric=per_metric,
            num_prompts=self.num_prompts,
            eval_seeds=self.eval_seeds,
            cache_hits=self.evaluator.get_cache_hits(),
            unique_prompts=self.evaluator.get_cache_size(),
            output_dir=image_output_dir,
            per_metric_images=per_metric_images,
        )
        (image_output_dir / "results.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False)
        )
        return record

    def process_batch(
        self, image_paths: List[str], base_output_dir, *, start: int = 0
    ) -> List[Dict]:
        base_output_dir = Path(base_output_dir)
        base_output_dir.mkdir(parents=True, exist_ok=True)
        records: List[Dict] = []
        for offset, image_path in enumerate(image_paths):
            idx = start + offset
            image_output_dir = (
                base_output_dir / f"batch_image_{idx:03d}" / f"image_{idx:03d}"
            )
            results_file = image_output_dir / "results.json"
            if results_file.exists():
                self._log(f"SKIP (already processed): {results_file}")
                try:
                    rec = json.loads(results_file.read_text())
                    rec["image_id"] = idx
                    records.append(rec)
                except (json.JSONDecodeError, OSError):
                    self._log(f"WARNING: could not load {results_file}")
                continue
            if not Path(image_path).exists():
                self._log(f"WARNING: image not found: {image_path}")
                continue
            try:
                rec = self.process_image(image_path, idx, image_output_dir)
                records.append(rec)
            except Exception as exc:  # keep batch going on a single failure
                self._log(f"ERROR processing {image_path}: {exc}")
                continue

        write_batch_outputs(
            records, base_output_dir, self.metrics, successful=len(records)
        )
        return records

    @classmethod
    def from_args(cls, args) -> "BaselinePipeline":
        """Build a pipeline with real models from parsed CLI args."""
        import torch
        from evolution.evaluator import PromptEvaluator
        from models.diffusion import DiffusionGenerator
        from models.similarity import SimilarityCalculator
        from models.vlm import VLMCaptioner

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        metrics = list(args.metrics)

        vlm = VLMCaptioner(
            model_name=args.vlm_model,
            device=device,
            template_mode=getattr(args, "template_mode", "structured"),
        )
        diffusion = DiffusionGenerator(model_name=args.diffusion_model, device=device)

        calculators = [SimilarityCalculator(model_name=m, device=device) for m in metrics]
        metric_keys = {m: calc.model_name for m, calc in zip(metrics, calculators)}

        evaluator = PromptEvaluator(
            diffusion_model=diffusion,
            similarity_calculator=calculators[0],
            auxiliary_similarity_calculators=calculators[1:],
            eval_seeds=args.eval_seeds,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
        )
        return cls(
            vlm=vlm,
            evaluator=evaluator,
            diffusion=diffusion,
            metrics=metrics,
            metric_keys=metric_keys,
            num_prompts=args.num_prompts,
            eval_seeds=args.eval_seeds,
            save_images=args.save_images,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
        )
