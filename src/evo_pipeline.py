#!/usr/bin/env python3
"""
Evolutionary Prompt Inversion Pipeline

Optimizes text prompts to best reconstruct input images using evolutionary algorithms.
"""

import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from evolution.evaluator import PromptEvaluator
from evolution.evoluter import GAEvoluter, IterativeVLMEvoluter
from models.diffusion import DiffusionGenerator
from models.similarity import SimilarityCalculator, VLMSimilarityCalculator
from models.vlm import VLMCaptioner
from utils.cli_args import (
    add_auxiliary_similarity_args,
    add_diffusion_args,
    add_logging_args,
    add_memory_args,
    add_model_args,
    add_wandb_args,
)
from utils.logging_utils import setup_logging
from utils.wandb_logger import WandBLogger


class EvolutionaryPipeline:
    """Pipeline for evolutionary prompt inversion."""

    def __init__(self, args):
        self.args = args
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_str)

        # Setup output directory
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = setup_logging(self.output_dir / "evolution.log")
        self.logger.info(f"Initializing evolutionary pipeline with args: {vars(args)}")

        # Initialize models
        self.offload_to_cpu = getattr(args, "offload_to_cpu", False)
        self.logger.info(f"Loading models... (CPU offloading: {self.offload_to_cpu})")
        vlm_kwargs = {}
        if args.vlm_model == "qwen-3-vl-thinking":
            vlm_kwargs["max_thinking_tokens"] = getattr(
                args, "max_thinking_tokens", 1024
            )
        self.export_reasoning = getattr(args, "export_reasoning", False)
        self.vlm_captioner = VLMCaptioner(
            model_name=args.vlm_model,
            device=self.device,
            template_mode=getattr(args, "template_mode", "structured"),
            init_template_mode=getattr(args, "init_template_mode", None),
            crossover_template_mode=getattr(args, "crossover_template_mode", None),
            mutation_template_mode=getattr(args, "mutation_template_mode", None),
            export_reasoning=self.export_reasoning,
            **vlm_kwargs,
        )
        if self.offload_to_cpu:
            # Offload VLM to CPU immediately to free VRAM for diffusion model loading
            self.vlm_captioner.offload_to_cpu()
        self.diffusion_generator = DiffusionGenerator(
            model_name=args.diffusion_model,
            device=self.device,
            offload=self.offload_to_cpu,
        )

        # Initialize primary similarity calculator
        self.similarity_calculator = SimilarityCalculator(
            model_name=args.similarity_model, device=self.device
        )
        self.logger.info(f"Loaded primary similarity model: {args.similarity_model}")

        # Initialize VLM similarity scorer (post-hoc, reuses existing VLM)
        self.use_vlm_scoring = "vlm-score" in args.auxiliary_similarity_models
        if self.use_vlm_scoring:
            self.vlm_similarity = VLMSimilarityCalculator(
                vlm_captioner=self.vlm_captioner
            )
            self.logger.info(
                "VLM similarity scoring enabled (post-hoc, reuses VLM captioner)"
            )

        # Initialize auxiliary similarity calculators (skip vlm-score, handled above)
        self.auxiliary_similarity_calculators = []
        for aux_model in args.auxiliary_similarity_models:
            if aux_model == "vlm-score":
                continue
            aux_calc = SimilarityCalculator(model_name=aux_model, device=self.device)
            self.auxiliary_similarity_calculators.append(aux_calc)
            self.logger.info(f"Loaded auxiliary similarity model: {aux_model}")

        self.logger.info("All models loaded successfully")

        # Initialize evaluator
        self.evaluator = PromptEvaluator(
            diffusion_model=self.diffusion_generator,
            similarity_calculator=self.similarity_calculator,
            auxiliary_similarity_calculators=self.auxiliary_similarity_calculators,
            eval_seeds=args.eval_seeds,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            height=args.height,
            width=args.width,
        )

        # Initialize evoluter based on mode
        if args.evolution_mode == "ga":
            self.evoluter = GAEvoluter(
                vlm_captioner=self.vlm_captioner,
                evaluator=self.evaluator,
                population_size=args.population_size,
                num_generations=args.num_generations,
                selection_mode=args.selection_mode,
                mutation_rate=args.mutation_rate,
                operator_image_blind=getattr(args, "operator_image_blind", False),
                logger=self.logger,
            )
        elif args.evolution_mode == "iterative-vlm":
            self.evoluter = IterativeVLMEvoluter(
                vlm_captioner=self.vlm_captioner,
                evaluator=self.evaluator,
                t_iter=getattr(args, "t_iter", 55),
                eval_seeds=args.eval_seeds,
                operator_image_blind=getattr(args, "operator_image_blind", False),
                logger=self.logger,
            )
        else:
            self.evoluter = None

        # WandB configuration
        self.wandb_enabled = not args.disable_wandb
        self.wandb_project = args.wandb_project
        self.wandb_entity = args.wandb_entity
        self.wandb_group = (
            args.wandb_group
            or f"evolution_{args.evolution_mode}_{datetime.now().strftime('%Y%m%d')}"
        )
        self.wandb_tags = args.wandb_tags or []
        self.wandb_tags.extend(["evolution", args.evolution_mode])

        self.log_images_flag = args.log_images

        # Results storage
        self.results = []

    def generate_initial_population(
        self, image: Image.Image, num_prompts: int, wandb_logger: WandBLogger
    ) -> List[str]:
        """Generate initial population of prompts.

        Args:
            image: Input image
            num_prompts: Number of prompts to generate

        Returns:
            List of initial prompts
        """
        self.logger.info(f"Generating initial population of {num_prompts} prompts...")

        prompts = self.vlm_captioner.generate_diffusion_prompts(
            image,
            num_variants=num_prompts,
            temperature=0.7,
        )

        # Capture init reasoning (populated when export_reasoning=True)
        self._last_init_reasoning = self.vlm_captioner.get_last_reasoning()

        self.logger.info(f"Generated {len(prompts)} caption variants")
        wandb_logger.log_initial_population(prompts)
        return prompts

    def _build_fitness_metrics(
        self, prefix: str, calculator_name: str, scores: list
    ) -> Dict:
        """Build a mean/std/min/max metrics dict for fitness scores.

        Args:
            prefix: Metric key prefix (e.g. "baseline" or "evolution")
            calculator_name: Name of the similarity calculator
            scores: List of fitness scores

        Returns:
            Dictionary with {prefix}/{calculator_name}/fitness_{stat} keys
        """
        return {
            f"{prefix}/{calculator_name}/fitness_mean": float(np.mean(scores)),
            f"{prefix}/{calculator_name}/fitness_std": float(np.std(scores)),
            f"{prefix}/{calculator_name}/fitness_min": float(np.min(scores)),
            f"{prefix}/{calculator_name}/fitness_max": float(np.max(scores)),
        }

    def _log_best_caption_metrics(
        self,
        wandb_logger,
        prefix: str,
        best_fitness: float,
        best_caption: str,
        best_idx: int,
        aux_scores: Dict,
    ) -> None:
        """Log best caption metrics to WandB.

        Args:
            wandb_logger: WandBLogger instance
            prefix: Metric key prefix (e.g. "baseline" or "evolution")
            best_fitness: Best fitness score
            best_caption: Best caption text
            best_idx: Index of the best caption
            aux_scores: Auxiliary similarity scores dict
        """
        metrics = {
            f"{prefix}/{self.similarity_calculator.model_name}/best_fitness": best_fitness,
            f"{prefix}/best_caption_id": best_idx,
        }
        for model_name, score in aux_scores.items():
            metrics[f"{prefix}/{model_name}/best_fitness"] = score
        metrics[f"{prefix}/best_caption"] = best_caption
        wandb_logger.log_to_summary(metrics)

    def _compute_vlm_score(
        self, original_image: Image.Image, generated_images: List[Image.Image]
    ) -> float:
        """Compute VLM similarity between original and generated images.

        Reloads the VLM to GPU, scores each generated image against the original,
        averages the scores, then offloads the VLM back to CPU.

        Args:
            original_image: The original target image.
            generated_images: List of images generated from the best caption.

        Returns:
            Mean VLM similarity score in [0, 1].
        """
        if self.offload_to_cpu:
            self.vlm_captioner.reload_to_device()
        try:
            scores = self.vlm_similarity.compute_image_similarity_batch(
                originals=[original_image] * len(generated_images),
                generateds=generated_images,
            )
        finally:
            if self.offload_to_cpu:
                self.vlm_captioner.offload_to_cpu()
        mean_score = float(np.mean(scores))
        self.logger.info(
            f"VLM similarity scores: {[f'{s:.3f}' for s in scores]}, mean: {mean_score:.3f}"
        )
        return mean_score

    def baseline_evaluation(
        self,
        image: Image.Image,
        image_id: int,
        image_output_dir: Path,
        wandb_logger: WandBLogger,
    ) -> Dict:
        """Run baseline (non-evolutionary) evaluation.

        Args:
            image: Input image
            image_id: Image identifier
            image_output_dir: Output directory for this image
            wandb_logger: WandBLogger instance

        Returns:
            Baseline results dictionary
        """
        self.logger.info("Running baseline evaluation (no evolution)...")

        # Generate captions
        num_captions = self.args.population_size
        captions = self.generate_initial_population(image, num_captions, wandb_logger)

        if self.offload_to_cpu:
            # Offload VLM to CPU — it's no longer needed in baseline mode
            self.vlm_captioner.offload_to_cpu()
            self.logger.info(
                "VLM offloaded to CPU to free VRAM for diffusion evaluation"
            )

        # Save captions (with reasoning when enabled)
        captions_data = captions
        if self.export_reasoning and self._last_init_reasoning:
            captions_data = {
                "prompts": captions,
                "reasoning": self._last_init_reasoning,
            }
        with open(image_output_dir / "baseline_captions.json", "w") as f:
            json.dump(captions_data, f, indent=2, ensure_ascii=False)

        # Evaluate all captions
        self.logger.info("Evaluating captions...")
        fitness_scores = self.evaluator.evaluate_batch(captions, image)

        # Log fitness distribution (primary similarity model)
        metrics = self._build_fitness_metrics(
            "baseline", self.similarity_calculator.model_name, fitness_scores
        )

        # Log auxiliary similarity distributions
        for aux_sim in self.auxiliary_similarity_calculators:
            aux_scores = [
                self.evaluator.aux_evaluated_prompts[i][caption]
                for i, calc in enumerate(self.auxiliary_similarity_calculators)
                if calc == aux_sim
                for caption in captions
                if caption in self.evaluator.aux_evaluated_prompts[i]
            ]
            if aux_scores:
                metrics.update(
                    self._build_fitness_metrics(
                        "baseline", aux_sim.model_name, aux_scores
                    )
                )

        wandb_logger.log_to_summary(metrics)

        # Find best
        best_idx = np.argmax(fitness_scores)
        best_caption = captions[best_idx]
        best_fitness = fitness_scores[best_idx]

        self.logger.info(f"Best baseline caption: {best_caption}")
        self.logger.info(
            f"Best baseline fitness ({self.similarity_calculator.model_name}): {best_fitness:.4f}"
        )

        # Log auxiliary scores for best caption
        best_aux_scores = self.evaluator.get_auxiliary_scores(best_caption)
        for model_name, score in best_aux_scores.items():
            self.logger.info(f"  {model_name}: {score:.4f}")

        # Log best caption metrics to wandb
        self._log_best_caption_metrics(
            wandb_logger,
            "baseline",
            best_fitness,
            best_caption,
            best_idx,
            best_aux_scores,
        )

        # Generate images from best caption
        self.logger.info("Generating images from best baseline caption...")
        seeds = [random.randint(0, 2**32 - 1) for _ in range(self.args.eval_seeds)]
        best_images = self.diffusion_generator.generate_batch(
            prompts=[best_caption],
            seeds=seeds,
            num_inference_steps=self.args.num_inference_steps,
            guidance_scale=self.args.guidance_scale,
            height=self.args.height,
            width=self.args.width,
        )

        # Save generated images
        baseline_dir = image_output_dir / "baseline"
        baseline_dir.mkdir(exist_ok=True)
        for i, img in enumerate(best_images):
            img.save(baseline_dir / f"generated_{i:02d}.png")

        # Log best caption images to wandb
        if self.log_images_flag:
            for i, img in enumerate(best_images):
                wandb_logger.log_image(
                    f"baseline/best_caption_image_{i}",
                    img,
                    caption=f"Best baseline caption (seed {i})",
                )

        # Compute VLM similarity score for best caption (post-hoc)
        if self.use_vlm_scoring:
            vlm_score = self._compute_vlm_score(image, best_images)
            best_aux_scores["vlm-score"] = vlm_score
            wandb_logger.log_to_summary({"baseline/vlm-score/best_fitness": vlm_score})

        # Create and log results table
        table_data = []
        columns = [
            "caption_id",
            "caption",
            f"fitness_{self.similarity_calculator.model_name}",
        ]

        # Add auxiliary similarity columns
        for aux_sim in self.auxiliary_similarity_calculators:
            columns.append(f"fitness_{aux_sim.model_name}")

        for i, (caption, fitness) in enumerate(zip(captions, fitness_scores)):
            row = [i, caption, fitness]

            # Add auxiliary scores
            aux_scores = self.evaluator.get_auxiliary_scores(caption)
            for aux_sim in self.auxiliary_similarity_calculators:
                row.append(aux_scores.get(aux_sim.model_name, None))

            table_data.append(row)

        if wandb_logger.enabled:
            table = wandb_logger.wandb.Table(columns=columns, data=table_data)
            wandb_logger.log_table("baseline/all_captions", table)

        results = {
            "best_caption": best_caption,
            "best_fitness": float(best_fitness),
            "best_fitness_model": self.similarity_calculator.model_name,
            "all_captions": captions,
            "all_fitness": [float(f) for f in fitness_scores],
            "all_fitness_model": self.similarity_calculator.model_name,
        }

        # Add all similarity scores
        all_similarity_scores = {}
        for caption in captions:
            all_similarity_scores[caption] = self.evaluator.get_all_similarity_scores(
                caption,
            )
        results["all_similarity_scores"] = all_similarity_scores

        # Add auxiliary best scores (merge VLM score if computed)
        results["best_auxiliary_scores"] = self.evaluator.get_auxiliary_scores(
            best_caption,
        )
        if self.use_vlm_scoring and "vlm-score" in best_aux_scores:
            results["best_auxiliary_scores"]["vlm-score"] = best_aux_scores["vlm-score"]

        return results

    def evolutionary_evaluation(
        self,
        image: Image.Image,
        image_id: int,
        image_output_dir: Path,
        wandb_logger: WandBLogger,
    ) -> Dict:
        """Run evolutionary optimization.

        Args:
            image: Input image
            image_id: Image identifier
            image_output_dir: Output directory for this image
            wandb_logger: WandB logger instance

        Returns:
            Evolution results dictionary
        """
        self.logger.info(
            f"Running evolutionary optimization ({self.args.evolution_mode.upper()})..."
        )

        # Log VLM evolution templates
        vlm_evolution_templates = self.vlm_captioner.get_evolution_templates()
        wandb_logger.log_vlm_evolution_templates(vlm_evolution_templates)

        # Generate initial population. iterative-vlm is single-trajectory: 1 prompt.
        n_init = 1 if self.args.evolution_mode == "iterative-vlm" else self.args.population_size
        initial_captions = self.generate_initial_population(
            image, n_init, wandb_logger
        )

        # Save initial population (with reasoning when enabled)
        init_data = initial_captions
        if self.export_reasoning and self._last_init_reasoning:
            init_data = {
                "prompts": initial_captions,
                "reasoning": self._last_init_reasoning,
            }
        with open(image_output_dir / "initial_population.json", "w") as f:
            json.dump(init_data, f, indent=2, ensure_ascii=False)

        # Optionally log initial best caption's images
        if self.log_images_flag:
            self.logger.info("Generating images from initial best caption...")
            # Evaluate initial population to find best
            initial_fitness = [
                self.evaluator.evaluate(caption, image) for caption in initial_captions
            ]
            best_idx = initial_fitness.index(max(initial_fitness))
            initial_best_caption = initial_captions[best_idx]

            # Generate images
            seeds = [random.randint(0, 2**32 - 1) for _ in range(self.args.eval_seeds)]
            initial_best_images = self.diffusion_generator.generate_batch(
                prompts=[initial_best_caption],
                seeds=seeds,
                num_inference_steps=self.args.num_inference_steps,
                guidance_scale=self.args.guidance_scale,
                height=self.args.height,
                width=self.args.width,
            )

            # Log initial best images
            for i, img in enumerate(initial_best_images):
                wandb_logger.log_image(
                    f"evolution/gen_0_best_image_{i}",
                    img,
                    caption=f"Gen 0 best (seed {seeds[i]})",
                )

        # Run evolution
        best_evolved_prompt = self.evoluter.evolve(
            image=image,
            initial_population=initial_captions,
            wandb_logger=wandb_logger,
        )

        # Get evolution history
        history = self.evoluter.history

        self.logger.info("Evolution complete!")
        self.logger.info(f"Best evolved prompt: {best_evolved_prompt}")
        self.logger.info(
            f"Best fitness ({self.similarity_calculator.model_name}): {self.evoluter.best_fitness:.4f}"
        )

        # Log auxiliary scores for best evolved prompt
        best_aux_scores = self.evaluator.get_auxiliary_scores(best_evolved_prompt)
        for model_name, score in best_aux_scores.items():
            self.logger.info(f"  {model_name}: {score:.4f}")

        # Log final evolution metrics
        initial_best_fitness = max(
            history["best_fitness"][0] if history["best_fitness"] else 0.0, 0.0
        )
        final_best_fitness = self.evoluter.best_fitness
        improvement = final_best_fitness - initial_best_fitness
        improvement_pct = (
            (improvement / initial_best_fitness * 100)
            if initial_best_fitness > 0
            else 0.0
        )

        metrics = {
            f"evolution/{self.similarity_calculator.model_name}/final_best_fitness": final_best_fitness,
            f"evolution/{self.similarity_calculator.model_name}/initial_best_fitness": initial_best_fitness,
            f"evolution/{self.similarity_calculator.model_name}/improvement": improvement,
            f"evolution/{self.similarity_calculator.model_name}/improvement_pct": improvement_pct,
        }

        # Add auxiliary best scores
        for model_name, score in best_aux_scores.items():
            metrics[f"evolution/{model_name}/final_best_fitness"] = score

        # Log best prompt to summary
        metrics["evolution/best_prompt"] = best_evolved_prompt

        wandb_logger.log_to_summary(metrics)

        # Generate images from best evolved prompt
        self.logger.info("Generating images from best evolved prompt...")
        seeds = [random.randint(0, 2**32 - 1) for _ in range(self.args.eval_seeds)]
        best_images = self.diffusion_generator.generate_batch(
            prompts=[best_evolved_prompt],
            seeds=seeds,
            num_inference_steps=self.args.num_inference_steps,
            guidance_scale=self.args.guidance_scale,
            height=self.args.height,
            width=self.args.width,
        )

        # Save generated images
        evolved_dir = image_output_dir / "evolved"
        evolved_dir.mkdir(exist_ok=True)
        for i, img in enumerate(best_images):
            img.save(evolved_dir / f"generated_{i:02d}.png")

        # Log final best images if enabled
        if self.log_images_flag:
            for i, img in enumerate(best_images):
                wandb_logger.log_image(
                    f"evolution/final_best_image_{i}",
                    img,
                    caption=f"Final best (seed {seeds[i]})",
                )

        # Compute VLM similarity score for best evolved prompt (post-hoc)
        if self.use_vlm_scoring:
            vlm_score = self._compute_vlm_score(image, best_images)
            best_aux_scores["vlm-score"] = vlm_score
            wandb_logger.log_to_summary(
                {"evolution/vlm-score/final_best_fitness": vlm_score}
            )

        # Create and log evolution history table
        table_columns = [
            "generation",
            f"best_fitness_{self.similarity_calculator.model_name}",
            f"avg_fitness_{self.similarity_calculator.model_name}",
            "best_prompt",
        ]

        table_data = []
        for i in range(len(history["generation"])):
            row = [
                history["generation"][i],
                history["best_fitness"][i],
                history["avg_fitness"][i],
                history["best_prompt"][i],
            ]
            table_data.append(row)

        table = wandb_logger.wandb.Table(columns=table_columns, data=table_data)
        wandb_logger.log_table("evolution/history", table)

        # Save evolution history
        with open(image_output_dir / "evolution_history.json", "w") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        # Build results dictionary
        results = {
            "best_prompt": best_evolved_prompt,
            "best_fitness": float(self.evoluter.best_fitness),
            "best_fitness_model": self.similarity_calculator.model_name,
            "initial_population": initial_captions,
            "final_population": list(self.evoluter.population),
            "final_fitness": [float(f) for f in self.evoluter.fitness_scores],
            "final_fitness_model": self.similarity_calculator.model_name,
            "history": history,
        }

        # Add all similarity scores for final population
        final_similarity_scores = {}
        for prompt in self.evoluter.population:
            final_similarity_scores[prompt] = self.evaluator.get_all_similarity_scores(
                prompt,
            )
        results["final_similarity_scores"] = final_similarity_scores

        # Add auxiliary best scores (merge VLM score if computed)
        results["best_auxiliary_scores"] = self.evaluator.get_auxiliary_scores(
            best_evolved_prompt,
        )
        if self.use_vlm_scoring and "vlm-score" in best_aux_scores:
            results["best_auxiliary_scores"]["vlm-score"] = best_aux_scores["vlm-score"]

        return results

    def process_single_image(self, image_path: str, image_id: int) -> Dict:
        """Process a single image through the pipeline.

        Args:
            image_path: Path to input image
            image_id: Unique identifier for this image

        Returns:
            Dictionary with results
        """
        self.logger.info(f"\n{'=' * 80}")
        self.logger.info(f"Processing image {image_id}: {image_path}")
        self.logger.info(f"{'=' * 80}")

        # Initialize WandB run for this image
        from utils.wandb_logger import WandBLogger

        image_basename = Path(image_path).stem
        run_name = f"{image_basename}_{self.args.evolution_mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        config = {
            "image_id": image_id,
            "image_path": image_path,
            "evolution_mode": self.args.evolution_mode,
            "vlm_model": self.args.vlm_model,
            "diffusion_model": self.args.diffusion_model,
            "similarity_model": self.args.similarity_model,
            "auxiliary_similarity_models": self.args.auxiliary_similarity_models,
            "template_mode": getattr(self.args, "template_mode", "structured"),
            "init_template_mode": getattr(self.args, "init_template_mode", None),
            "crossover_template_mode": getattr(self.args, "crossover_template_mode", None),
            "mutation_template_mode": getattr(self.args, "mutation_template_mode", None),
            "max_thinking_tokens": getattr(self.args, "max_thinking_tokens", None),
            "export_reasoning": self.export_reasoning,
            "population_size": self.args.population_size,
            "num_generations": self.args.num_generations,
            "eval_seeds": self.args.eval_seeds,
            "selection_mode": self.args.selection_mode,
            "mutation_rate": self.args.mutation_rate,
            "num_inference_steps": self.args.num_inference_steps,
            "guidance_scale": self.args.guidance_scale,
            "width": self.args.width,
            "height": self.args.height,
            "seed": self.args.seed,
            "log_images": self.log_images_flag,
        }

        wandb_logger = WandBLogger(
            project=self.wandb_project,
            entity=self.wandb_entity,
            run_name=run_name,
            group=self.wandb_group,
            tags=self.wandb_tags,
            config=config,
            enabled=self.wandb_enabled,
        )

        # Load image
        original_image = Image.open(image_path).convert("RGB")

        # Create output directory for this image
        image_output_dir = self.output_dir / f"image_{image_id:03d}"
        image_output_dir.mkdir(exist_ok=True)

        # Save original image
        original_image.save(image_output_dir / "original.png")

        # Log original image to wandb
        if self.log_images_flag:
            wandb_logger.log_image(
                "original_image", original_image, caption="Input image"
            )

        # Clear evaluator cache for new image
        self.evaluator.clear_cache()
        if self.evoluter is not None:
            self.evoluter.clear_history()

        # Reset per-image VLM compute counters (output tokens, generate-call count)
        if hasattr(self.vlm_captioner, "reset_compute_counters"):
            self.vlm_captioner.reset_compute_counters()

        if self.offload_to_cpu:
            # Ensure VLM is on device (may have been offloaded by a previous image)
            self.vlm_captioner.reload_to_device()

        # Run evaluation based on mode
        if self.args.evolution_mode == "none":
            eval_results = self.baseline_evaluation(
                original_image, image_id, image_output_dir, wandb_logger
            )
        else:
            eval_results = self.evolutionary_evaluation(
                original_image, image_id, image_output_dir, wandb_logger
            )

        # Per-image VLM compute (output tokens + generate-call count). The
        # counter is reset above; here we read whatever was accumulated.
        vlm_output_tokens = 0
        vlm_calls = 0
        if hasattr(self.vlm_captioner, "get_total_output_tokens"):
            vlm_output_tokens = int(self.vlm_captioner.get_total_output_tokens())
        if hasattr(self.vlm_captioner, "get_total_vlm_calls"):
            vlm_calls = int(self.vlm_captioner.get_total_vlm_calls())

        # Compile results
        results = {
            "image_id": image_id,
            "image_path": image_path,
            "evolution_mode": self.args.evolution_mode,
            "population_size": self.args.population_size,
            "num_generations": self.args.num_generations,
            "eval_seeds": self.args.eval_seeds,
            "unique_prompts_evaluated": self.evaluator.get_cache_size(),
            "cache_hits": self.evaluator.get_cache_hits(),
            "vlm_output_tokens": vlm_output_tokens,
            "vlm_generate_calls": vlm_calls,
            **eval_results,
            "output_dir": str(image_output_dir),
        }
        wandb_logger.log_to_summary({
            "compute/vlm_output_tokens": vlm_output_tokens,
            "compute/vlm_generate_calls": vlm_calls,
        })

        # Log cache statistics to wandb
        cache_size = self.evaluator.get_cache_size()
        cache_hits = self.evaluator.get_cache_hits()
        total_evaluations = self.args.population_size * (1 + self.args.num_generations)
        wandb_logger.log_to_summary(
            {
                "cache/unique_prompts": cache_size,
                "cache/hits": cache_hits,
                "cache/hit_rate": (
                    cache_hits / total_evaluations if total_evaluations > 0 else 0
                ),
            }
        )

        # Save results
        with open(image_output_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Finish wandb run for this image
        wandb_logger.finish()

        return results

    def run(self, image_paths: List[str]):
        """Run the pipeline on multiple images.

        Args:
            image_paths: List of paths to input images
        """
        self.logger.info(f"Starting pipeline for {len(image_paths)} images")

        for idx, image_path in enumerate(image_paths):
            try:
                result = self.process_single_image(image_path, idx)
                self.results.append(result)
            except Exception as e:
                self.logger.error(f"Error processing image {image_path}: {str(e)}")
                self.logger.exception(e)

        # Save final summary
        self.save_summary()

    def save_summary(self):
        """Save overall pipeline summary."""
        summary = {
            "pipeline_config": {
                "evolution_mode": self.args.evolution_mode,
                "vlm_model": self.args.vlm_model,
                "template_mode": getattr(self.args, "template_mode", "structured"),
                "init_template_mode": getattr(self.args, "init_template_mode", None),
                "crossover_template_mode": getattr(self.args, "crossover_template_mode", None),
                "mutation_template_mode": getattr(self.args, "mutation_template_mode", None),
                "diffusion_model": self.args.diffusion_model,
                "similarity_model": self.args.similarity_model,
                "auxiliary_similarity_models": self.args.auxiliary_similarity_models,
                "population_size": self.args.population_size,
                "num_generations": self.args.num_generations,
                "selection_mode": self.args.selection_mode,
                "mutation_rate": self.args.mutation_rate,
                "eval_seeds": self.args.eval_seeds,
                "num_inference_steps": self.args.num_inference_steps,
                "guidance_scale": self.args.guidance_scale,
                "width": self.args.width,
                "height": self.args.height,
            },
            "num_images_processed": len(self.results),
            "results": self.results,
            "timestamp": datetime.now().isoformat(),
        }

        summary_path = self.output_dir / "evolution_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        self.logger.info(f"\nPipeline complete! Summary saved to {summary_path}")

        # Print statistics
        if self.results:
            if self.args.evolution_mode == "none":
                avg_best_fitness = np.mean([r["best_fitness"] for r in self.results])
                self.logger.info("\nOverall Statistics:")
                self.logger.info(f"  Images processed: {len(self.results)}")
                self.logger.info(f"  Average best fitness: {avg_best_fitness:.4f}")
            else:
                avg_best_fitness = np.mean([r["best_fitness"] for r in self.results])
                avg_initial_best = np.mean(
                    [max(r["history"]["best_fitness"][:1]) for r in self.results]
                )
                avg_improvement = avg_best_fitness - avg_initial_best

                self.logger.info("\nOverall Statistics:")
                self.logger.info(f"  Images processed: {len(self.results)}")
                self.logger.info(f"  Average initial fitness: {avg_initial_best:.4f}")
                self.logger.info(f"  Average final fitness: {avg_best_fitness:.4f}")
                self.logger.info(f"  Average improvement: {avg_improvement:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Evolutionary Prompt Inversion Pipeline"
    )

    # Input/Output
    parser.add_argument(
        "--input-images",
        type=str,
        nargs="+",
        required=True,
        help="Paths to input images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output_evolution",
        help="Output directory for results (default: ./output_evolution)",
    )

    # Model selection
    add_model_args(parser)
    add_auxiliary_similarity_args(parser)

    # Evolution settings
    parser.add_argument(
        "--evolution-mode",
        type=str,
        default="ga",
        choices=["none", "ga", "iterative-vlm"],
        help="Evolution mode: none (baseline), ga (genetic algorithm), "
             "iterative-vlm (single-trajectory compute-matched baseline) (default: ga)",
    )
    parser.add_argument(
        "--operator-image-blind",
        action="store_true",
        default=False,
        help="When set, evolution operators (crossover/mutation in GA, or "
             "refine in iterative-vlm) drop the target image and refine on "
             "prompt text alone. Init still uses the image. Used for the "
             "image-conditioning ablation.",
    )
    parser.add_argument(
        "--t-iter",
        type=int,
        default=55,
        help="Number of refinement rounds for --evolution-mode iterative-vlm "
             "(default: 55, compute-matched to GA at N=10, T=5).",
    )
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
        help="Number of seeds per caption for fitness evaluation (default: 3)",
    )

    # Diffusion parameters
    add_diffusion_args(parser)

    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    # WandB Configuration
    add_wandb_args(parser)

    # Conditional Logging Flags
    add_logging_args(parser)

    # Memory Management
    add_memory_args(parser)

    args = parser.parse_args()

    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Validate input images
    for img_path in args.input_images:
        if not os.path.exists(img_path):
            print(f"Error: Image not found: {img_path}")
            return

    # Run pipeline
    pipeline = EvolutionaryPipeline(args)
    pipeline.run(args.input_images)


if __name__ == "__main__":
    main()
