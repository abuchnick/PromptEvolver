"""Evolutionary optimizers for prompt inversion."""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .evaluator import PromptEvaluator

if TYPE_CHECKING:
    from models.vlm import VLMCaptioner  # noqa: F401


class Evoluter(ABC):
    """Base class for evolutionary prompt optimization."""

    def __init__(
        self,
        vlm_captioner: VLMCaptioner,
        evaluator: PromptEvaluator,
        population_size: int = 10,
        num_generations: int = 5,
        logger: logging.Logger = None,
    ):
        """Initialize the evoluter.

        Args:
            vlm_captioner: VLM captioner for generating and evolving prompts
            evaluator: PromptEvaluator for fitness calculation
            population_size: Number of prompts in population
            num_generations: Number of evolution iterations
            logger: Logger instance (creates default if None)
        """
        self.vlm = vlm_captioner
        self.evaluator = evaluator
        self.population_size = population_size
        self.num_generations = num_generations
        self.logger = logger or logging.getLogger(__name__)

        # Evolution state
        self.population: List[str] = []
        self.fitness_scores: List[float] = []
        self.best_prompt: Optional[str] = None
        self.best_fitness: float = -float("inf")

        # Evolution history
        self.history: Dict[str, List] = defaultdict(list)

    def initialize_population(
        self, image: Image.Image, initial_prompts: Optional[List[str]] = None
    ) -> None:
        """Initialize the population with prompts.

        Args:
            image: Input image
            initial_prompts: Initial prompts to use as population.
                             If None or too few, generates additional prompts.
        """
        self.logger.info("Initializing population...")

        if initial_prompts is None:
            initial_prompts = []

        # Generate additional prompts if needed
        num_needed = self.population_size - len(initial_prompts)
        if num_needed > 0:
            self.logger.info(
                f"Generating {num_needed} additional initial diffusion prompts..."
            )
            additional = self.vlm.generate_diffusion_prompts(
                image,
                num_variants=num_needed,
                temperature=0.7,
            )
            initial_prompts.extend(additional)

        # Trim to population size if we have too many
        self.population = initial_prompts[: self.population_size]

        # Evaluate initial population
        self.logger.info("Evaluating initial population...")
        self.fitness_scores = self.evaluator.evaluate_batch(self.population, image)

        # Track best
        best_idx = np.argmax(self.fitness_scores)
        self.best_fitness = self.fitness_scores[best_idx]
        self.best_prompt = self.population[best_idx]

        self.logger.info(f"Initial best fitness: {self.best_fitness:.4f}")
        self.logger.info(f"Initial best prompt: {self.best_prompt}")

    def update_history(self, generation: int) -> None:
        """Update evolution history.

        Args:
            generation: Current generation number
        """
        self.history["generation"].append(generation)
        self.history["best_fitness"].append(self.best_fitness)
        self.history["avg_fitness"].append(float(np.mean(self.fitness_scores)))
        self.history["best_prompt"].append(self.best_prompt)

    def clear_history(self) -> None:
        """Clear evolution history."""
        self.history.clear()
        self.best_prompt = None
        self.best_fitness = -float("inf")
        self.fitness_scores = []
        self.population = []

    @abstractmethod
    def evolve_step(self, image: Image.Image, generation: int) -> None:
        """Perform one evolution step.

        Args:
            image: Input image
            generation: Current generation number
        """
        pass

    def evolve(
        self,
        image: Image.Image,
        initial_population: List[str] = None,
        wandb_logger=None,
    ) -> str:
        """Run the evolutionary optimization.

        Args:
            image: Input image
            initial_population: Initial captions for population
            wandb_logger: WandB logger instance (optional)

        Returns:
            Best evolved prompt
        """
        # Initialize population
        self.initialize_population(image, initial_population)

        # Update history for generation 0
        self.update_history(0)

        # Log generation 0 to wandb if enabled
        if wandb_logger:
            wandb_logger.log_evolution_step(
                generation=0,
                best_fitness=self.best_fitness,
                avg_fitness=float(np.mean(self.fitness_scores)),
                best_prompt=self.best_prompt,
                population=self.population,
                images=None,
            )

        # Evolution loop
        for generation in range(1, self.num_generations + 1):
            self.logger.info(f"\n{'=' * 80}")
            self.logger.info(f"Generation {generation}/{self.num_generations}")
            self.logger.info(f"{'=' * 80}")

            self.evolve_step(image, generation)

            # Update history
            self.update_history(generation)

            # Log progress
            avg_fitness = np.mean(self.fitness_scores)
            self.logger.info(f"Generation {generation} complete:")
            self.logger.info(f"  Best fitness: {self.best_fitness:.4f}")
            self.logger.info(f"  Avg fitness: {avg_fitness:.4f}")
            self.logger.info(f"  Best prompt: {self.best_prompt}")

            # Log to wandb if enabled
            if wandb_logger:
                wandb_logger.log_evolution_step(
                    generation=generation,
                    best_fitness=self.best_fitness,
                    avg_fitness=avg_fitness,
                    best_prompt=self.best_prompt,
                    population=self.population,
                    images=None,
                )

        return self.best_prompt


class GAEvoluter(Evoluter):
    """Genetic Algorithm evoluter with VLM-based crossover and mutation."""

    def __init__(
        self,
        vlm_captioner: VLMCaptioner,
        evaluator: PromptEvaluator,
        population_size: int = 10,
        num_generations: int = 5,
        selection_mode: str = "tournament",
        mutation_rate: float = 0.1,
        operator_image_blind: bool = False,
        logger: logging.Logger = None,
    ):
        """Initialize GA evoluter.

        Args:
            vlm_captioner: VLM captioner for generating and evolving prompts
            evaluator: PromptEvaluator for fitness calculation
            population_size: Number of prompts in population
            num_generations: Number of evolution iterations
            selection_mode: Parent selection strategy ("tournament" or "roulette")
            mutation_rate: Probability of mutation after crossover
            operator_image_blind: When True, crossover and mutation operators
                receive only prompt text (no target image). Init still uses
                the image. Used for the image-conditioning ablation.
            logger: Logger instance
        """
        super().__init__(
            vlm_captioner, evaluator, population_size, num_generations, logger,
        )
        self.selection_mode = selection_mode
        self.mutation_rate = mutation_rate
        self.operator_image_blind = operator_image_blind

    def tournament_selection(self, tournament_size: int = 2) -> str:
        """Select a parent using tournament selection.

        Args:
            tournament_size: Number of individuals in tournament

        Returns:
            Selected parent caption
        """
        # Randomly select tournament_size individuals
        indices = random.sample(range(self.population_size), tournament_size)
        # Return the one with best fitness
        best_idx = max(indices, key=lambda i: self.fitness_scores[i])
        return self.population[best_idx]

    def roulette_selection(self) -> str:
        """Select a parent using roulette wheel selection.

        Returns:
            Selected parent caption
        """
        # Shift fitness to be non-negative
        min_fitness = min(self.fitness_scores)
        shifted_fitness = [f - min_fitness + 1e-6 for f in self.fitness_scores]
        total_fitness = sum(shifted_fitness)

        # Roulette wheel selection
        probabilities = [f / total_fitness for f in shifted_fitness]
        return random.choices(self.population, weights=probabilities, k=1)[0]

    def select_parents(self) -> Tuple[str, str]:
        """Select two parents for crossover.

        Returns:
            Tuple of (parent1, parent2)
        """
        if self.selection_mode == "tournament":
            parent1 = self.tournament_selection()
            parent2 = self.tournament_selection()
        elif self.selection_mode == "roulette":
            parent1 = self.roulette_selection()
            parent2 = self.roulette_selection()
        else:
            raise ValueError(f"Unknown selection_mode: {self.selection_mode}")

        return parent1, parent2

    def evolve_step(self, image: Image.Image, generation: int) -> None:
        """Perform one GA evolution step.

        Args:
            image: Input image
            generation: Current generation number
        """
        offspring = []
        offspring_fitness = []
        _export_reasoning = getattr(self.vlm, "export_reasoning", False)
        offspring_reasoning = [] if _export_reasoning else None

        # Operators receive None instead of the image when image-blind ablation is on
        op_image = None if self.operator_image_blind else image

        # Generate offspring
        for i in range(self.population_size):
            self.logger.info(f"  Creating offspring {i + 1}/{self.population_size}...")

            # Select parents
            parent1, parent2 = self.select_parents()

            # Crossover
            crossover_reason = ""
            try:
                child = self.vlm.crossover_prompts(op_image, parent1, parent2)
                self.logger.info(f"    Crossover result: {child}")
                if _export_reasoning:
                    r = self.vlm.get_last_reasoning()
                    crossover_reason = r[0] if r else ""
            except Exception as e:
                self.logger.warning(f"    Crossover failed: {e}, keeping parent1")
                child = parent1

            # Mutation
            mutation_reason = ""
            if random.random() < self.mutation_rate:
                self.logger.info("    Applying mutation...")
                try:
                    child = self.vlm.mutate_prompt(op_image, child)
                    self.logger.info(f"    Mutation result: {child}")
                    if _export_reasoning:
                        r = self.vlm.get_last_reasoning()
                        mutation_reason = r[0] if r else ""
                except Exception as e:
                    self.logger.warning(f"    Mutation failed: {e}, keeping child as-is")

            # Evaluate offspring (always uses the real target image for fitness)
            fitness = self.evaluator.evaluate(child, image)
            self.logger.info(f"    Fitness: {fitness:.4f}")

            offspring.append(child)
            offspring_fitness.append(fitness)

            if _export_reasoning:
                offspring_reasoning.append({
                    "parents": [parent1, parent2],
                    "child": child,
                    "crossover_reasoning": crossover_reason,
                    "mutation_reasoning": mutation_reason,
                })

        # Survivor selection: Top-k from combined parents + offspring
        combined_population = self.population + offspring
        combined_fitness = self.fitness_scores + offspring_fitness

        # Sort by fitness (descending)
        sorted_pairs = sorted(
            zip(combined_population, combined_fitness),
            key=lambda x: x[1],
            reverse=True,
        )

        # Select top population_size individuals
        self.population = [p for p, _ in sorted_pairs[: self.population_size]]
        self.fitness_scores = [f for _, f in sorted_pairs[: self.population_size]]

        # Update best
        if self.fitness_scores[0] > self.best_fitness:
            self.best_fitness = self.fitness_scores[0]
            self.best_prompt = self.population[0]

        # Store reasoning for this generation
        if offspring_reasoning is not None:
            self.history["reasoning"].append(offspring_reasoning)


class DEEvoluter(Evoluter):
    """Differential Evolution evoluter with VLM-based difference operations."""

    def __init__(
        self,
        vlm_captioner: VLMCaptioner,
        evaluator: PromptEvaluator,
        population_size: int = 10,
        num_generations: int = 5,
        use_best_as_base: bool = True,
        logger: logging.Logger = None,
    ):
        """Initialize DE evoluter.

        Args:
            vlm_captioner: VLM captioner for generating and evolving prompts
            evaluator: PromptEvaluator for fitness calculation
            population_size: Number of prompts in population
            num_generations: Number of evolution iterations
            use_best_as_base: If True, always use current best as caption_c (base)
            logger: Logger instance
        """
        super().__init__(
            vlm_captioner, evaluator, population_size, num_generations, logger,
        )
        if population_size < 4:
            raise ValueError(f"DE requires population_size >= 4, got {population_size}")
        self.use_best_as_base = use_best_as_base

    def evolve_step(self, image: Image.Image, generation: int) -> None:
        """Perform one DE evolution step.

        Args:
            image: Input image
            generation: Current generation number
        """
        new_population = []
        new_fitness = []

        # For each individual in population
        for i in range(self.population_size):
            self.logger.info(f"  Evolving individual {i + 1}/{self.population_size}...")

            current_prompt = self.population[i]
            current_fitness = self.fitness_scores[i]

            # Select 3 random others (excluding current)
            candidates = [j for j in range(self.population_size) if j != i]
            a_idx, b_idx, c_idx = random.sample(candidates, 3)

            caption_a = self.population[a_idx]
            caption_b = self.population[b_idx]

            # Use best as base if enabled, otherwise use random c
            if self.use_best_as_base:
                caption_c = self.best_prompt
            else:
                caption_c = self.population[c_idx]

            # Generate new candidate using DE strategy
            try:
                new_caption = self.vlm.differential_evolution_prompt(
                    image, caption_a, caption_b, caption_c,
                )
                self.logger.info(f"    DE result: {new_caption}")
            except Exception as e:
                self.logger.warning(f"    DE perturbation failed: {e}, keeping current")
                new_population.append(current_prompt)
                new_fitness.append(current_fitness)
                continue

            # Evaluate new candidate
            new_caption_fitness = self.evaluator.evaluate(new_caption, image)
            self.logger.info(f"    Fitness: {new_caption_fitness:.4f}")

            # Selection: keep better of current vs new
            if new_caption_fitness > current_fitness:
                new_population.append(new_caption)
                new_fitness.append(new_caption_fitness)
                self.logger.info(
                    f"    Accepted (improvement: {new_caption_fitness - current_fitness:.4f})"
                )
            else:
                new_population.append(current_prompt)
                new_fitness.append(current_fitness)
                self.logger.info("    Rejected (keeping current)")

        # Update population
        self.population = new_population
        self.fitness_scores = new_fitness

        # Update best
        best_idx = np.argmax(self.fitness_scores)
        if self.fitness_scores[best_idx] > self.best_fitness:
            self.best_fitness = self.fitness_scores[best_idx]
            self.best_prompt = self.population[best_idx]


class IterativeVLMEvoluter(Evoluter):
    """Single-trajectory iterative VLM refinement (compute-matched baseline).

    The control SDq9 explicitly asks for: a non-evolutionary loop that
    re-queries the VLM with the best-so-far prompt + its rendering and
    asks for an improved prompt. Compute-matched to the GA at N=10, T=5,
    K=3 by setting t_iter=55 — yielding 56 VLM calls (1 init + 55 refine)
    and 168 T2I renderings ((1 + 55) * K=3) per image.

    Fitness reported per image is the mean over K renderings (matches
    GAEvoluter.evaluator.evaluate semantics for fair Table-1 comparison).
    The argmax-of-K rendering is cached as `best_render` and fed back to
    the next refine call as visual context.
    """

    def __init__(
        self,
        vlm_captioner: VLMCaptioner,
        evaluator: PromptEvaluator,
        t_iter: int = 55,
        eval_seeds: int = 3,
        operator_image_blind: bool = False,
        logger: logging.Logger = None,
    ):
        super().__init__(
            vlm_captioner, evaluator,
            population_size=1,
            num_generations=t_iter,
            logger=logger,
        )
        self.t_iter = t_iter
        self.eval_seeds = eval_seeds
        self.operator_image_blind = operator_image_blind
        self.best_render: Optional[Image.Image] = None

    def _render_and_score(
        self, prompt: str, target_image: Image.Image,
    ) -> Tuple[float, Image.Image]:
        """Render K times, score each, return (mean_score, argmax_render).

        Also populates the evaluator's primary + auxiliary similarity caches
        so downstream result-aggregation paths in evo_pipeline.py see the
        score under the prompt key.
        """
        seeds = [random.randint(0, 2**32 - 1) for _ in range(self.eval_seeds)]
        renders = self.evaluator.t2i.generate_batch(
            prompts=[prompt] * self.eval_seeds,
            seeds=seeds,
            num_inference_steps=self.evaluator.num_inference_steps,
            guidance_scale=self.evaluator.guidance_scale,
            height=self.evaluator.height,
            width=self.evaluator.width,
        )
        targets = [target_image] * self.eval_seeds
        sims = self.evaluator.sim.compute_image_similarity_batch(
            images1=renders, images2=targets,
        )
        mean_score = float(np.mean(sims))
        best_idx = int(np.argmax(sims))
        best_render = renders[best_idx]
        # Cache primary score
        self.evaluator.evaluated_prompts[prompt] = mean_score
        # Cache auxiliary scores
        for i, aux_sim in enumerate(self.evaluator.aux_sims):
            if prompt in self.evaluator.aux_evaluated_prompts[i]:
                continue
            aux_scores = aux_sim.compute_image_similarity_batch(
                images1=renders, images2=targets,
            )
            self.evaluator.aux_evaluated_prompts[i][prompt] = float(np.mean(aux_scores))
        return mean_score, best_render

    def initialize_population(
        self, image: Image.Image, initial_prompts: Optional[List[str]] = None,
    ) -> None:
        """Initialize with a single VLM-generated prompt + its best rendering."""
        self.logger.info("Initializing IterativeVLM baseline...")
        if not initial_prompts:
            initial_prompts = self.vlm.generate_diffusion_prompts(
                image, num_variants=1, temperature=0.7, use_verbalized=False,
            )
        prompt0 = initial_prompts[0]
        score, render = self._render_and_score(prompt0, image)
        self.population = [prompt0]
        self.fitness_scores = [score]
        self.best_prompt = prompt0
        self.best_fitness = score
        self.best_render = render
        self.logger.info(f"Init prompt: {prompt0}")
        self.logger.info(f"Init fitness: {score:.4f}")

    def evolve_step(self, image: Image.Image, generation: int) -> None:
        """One refine round with best-so-far ratchet."""
        try:
            new_prompt = self.vlm.refine_prompt(
                target_image=None if self.operator_image_blind else image,
                current_prompt=self.best_prompt,
                current_render=None if self.operator_image_blind else self.best_render,
            )
        except Exception as e:
            self.logger.warning(
                f"  Refine failed at iter {generation}: {e}. Keeping current state."
            )
            self.history.setdefault("candidate_fitness", []).append(None)
            self.history.setdefault("ratcheted", []).append(False)
            return

        new_score, new_render = self._render_and_score(new_prompt, image)
        self.history.setdefault("candidate_fitness", []).append(new_score)
        self.history.setdefault("candidate_prompt", []).append(new_prompt)

        ratcheted = new_score > self.best_fitness
        self.history.setdefault("ratcheted", []).append(ratcheted)

        if ratcheted:
            self.logger.info(
                f"  Iter {generation} RATCHET: {self.best_fitness:.4f} -> {new_score:.4f}"
            )
            self.best_prompt = new_prompt
            self.best_fitness = new_score
            self.best_render = new_render
            self.population = [new_prompt]
            self.fitness_scores = [new_score]
        else:
            self.logger.info(
                f"  Iter {generation} reject: candidate {new_score:.4f} <= best {self.best_fitness:.4f}"
            )
