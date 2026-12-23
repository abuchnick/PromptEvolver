"""Prompt fitness evaluator using T2I generation and image similarity."""

import random
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


class PromptEvaluator:
    """Evaluates prompt fitness by generating images and comparing to original.

    The evaluator measures how well a text prompt can reconstruct the original
    image through a text-to-image (T2I) model, using image-to-image similarity
    as the fitness metric.

    Supports multiple similarity calculators for comprehensive evaluation, but
    only one (primary) calculator guides the evolution process.
    """

    def __init__(
        self,
        diffusion_model,
        similarity_calculator,
        auxiliary_similarity_calculators: Optional[List] = None,
        eval_seeds: int = 3,
        num_inference_steps: int = None,
        guidance_scale: float = None,
        height: int = None,
        width: int = None,
    ):
        """Initialize the prompt evaluator.

        Args:
            diffusion_model: T2I diffusion model for generating images
            similarity_calculator: Primary model for computing image-to-image similarity (guides evolution)
            auxiliary_similarity_calculators: Additional similarity calculators for reporting (optional)
            eval_seeds: Number of seeds per caption for fitness evaluation
            num_inference_steps: T2I inference steps (uses model default if None)
            guidance_scale: T2I guidance scale (uses model default if None)
            height: Generated image height (uses model default if None)
            width: Generated image width (uses model default if None)
        """
        self.t2i = diffusion_model
        self.sim = similarity_calculator  # Primary calculator for fitness
        self.aux_sims = auxiliary_similarity_calculators or []  # Additional calculators
        self.eval_seeds = eval_seeds
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.height = height
        self.width = width

        # Cache for evaluated prompts to avoid redundant computation
        # Primary fitness cache
        self.evaluated_prompts: Dict[str, float] = {}
        # Auxiliary similarity caches (one per auxiliary calculator)
        self.aux_evaluated_prompts: List[Dict[str, float]] = [
            {} for _ in self.aux_sims
        ]
        # Number of times evaluate() returned a cached result
        self.cache_hits: int = 0

    def evaluate(
        self, caption: str, original_image: Image.Image,
    ) -> float:
        """Compute fitness of a caption for reconstructing original_image.

        Args:
            caption: Text caption to evaluate
            original_image: Original image to reconstruct

        Returns:
            Average image-to-image similarity score from primary calculator (higher is better)
        """
        # Check cache first
        if caption in self.evaluated_prompts:
            self.cache_hits += 1
            return self.evaluated_prompts[caption]

        # Generate random seeds for evaluation
        seeds = [random.randint(0, 2**32 - 1) for _ in range(self.eval_seeds)]

        # Generate images from caption
        generated_images = self.t2i.generate_batch(
            prompts=[caption] * self.eval_seeds,
            seeds=seeds,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            height=self.height,
            width=self.width,
        )

        # Compute image-to-image similarity using PRIMARY calculator (for fitness)
        similarities = self.sim.compute_image_similarity_batch(
            images1=generated_images, images2=[original_image] * len(generated_images)
        )

        # Average similarity across all seeds
        avg_similarity = float(np.mean(similarities))

        # Cache the result
        self.evaluated_prompts[caption] = avg_similarity

        # Compute auxiliary similarities (cached per caption)
        for i, aux_sim in enumerate(self.aux_sims):
            if caption not in self.aux_evaluated_prompts[i]:
                aux_similarities = aux_sim.compute_image_similarity_batch(
                    images1=generated_images,
                    images2=[original_image] * len(generated_images),
                )
                aux_avg_similarity = float(np.mean(aux_similarities))
                self.aux_evaluated_prompts[i][caption] = aux_avg_similarity

        return avg_similarity

    def get_auxiliary_scores(
        self, caption: str,
    ) -> Dict[str, float]:
        """Get auxiliary similarity scores for a caption.

        Args:
            caption: Text caption

        Returns:
            Dictionary mapping auxiliary calculator names to their scores
        """
        scores = {}
        for i, aux_sim in enumerate(self.aux_sims):
            if caption in self.aux_evaluated_prompts[i]:
                scores[aux_sim.model_name] = self.aux_evaluated_prompts[i][caption]
        return scores

    # TODO maybe can be further optimized and run operations in batching across different original images
    # Then we should use num_images_per_prompt parameter and pass the entire prompts list
    def evaluate_batch(
        self,
        captions: list[str],
        original_image: Image.Image,
    ) -> list[float]:
        """Evaluate multiple captions for an image.

        Args:
            captions: List of captions to evaluate
            original_image: Original image to reconstruct

        Returns:
            List of fitness scores corresponding to each caption
        """
        return [
            self.evaluate(caption, original_image)
            for caption in captions
        ]

    def clear_cache(self):
        """Clear the evaluation cache."""
        self.evaluated_prompts.clear()
        for aux_cache in self.aux_evaluated_prompts:
            aux_cache.clear()
        self.cache_hits = 0

    def get_cache_size(self) -> int:
        """Get the number of unique prompts evaluated."""
        return len(self.evaluated_prompts)

    def get_cache_hits(self) -> int:
        """Get the number of times evaluate() returned a cached result."""
        return self.cache_hits

    def get_all_similarity_scores(
        self, caption: str,
    ) -> Dict[str, float]:
        """Get all similarity scores (primary + auxiliary) for a caption.

        Args:
            caption: Text caption

        Returns:
            Dictionary mapping calculator names to their scores
        """
        scores = {self.sim.model_name: self.evaluated_prompts.get(caption, None)}
        scores.update(self.get_auxiliary_scores(caption))
        return {k: v for k, v in scores.items() if v is not None}
