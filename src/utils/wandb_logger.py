"""WandB logging utilities for prompt-inversion experiments."""

from typing import List, Optional

from PIL import Image


class WandBLogger:
    """Manages WandB logging for prompt-inversion experiments.

    Handles logging of:
    - Experiment configuration and hyperparameters
    - Images (original, generated, best captions)
    - Metrics (similarity, fitness scores)
    - Tables (captions with scores and images)
    - Evolution history (per-generation tracking)

    Attributes:
        enabled (bool): Whether wandb logging is active
        run: WandB run instance (or None if disabled)
    """

    def __init__(
        self,
        project: str = "prompt-inversion",
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[List[str]] = None,
        config: Optional[dict] = None,
        enabled: bool = True,
    ):
        """Initialize WandB logger.

        Args:
            project: WandB project name
            entity: WandB entity (team/username), uses default if None
            run_name: Name for this run (auto-generated if None)
            group: Group name for organizing related runs
            tags: List of tags for this run
            config: Experiment configuration to log
            enabled: Whether wandb logging is enabled (False = no-op)
        """
        self.enabled = enabled
        self.run = None
        self.wandb = None

        # Handle wandb not installed
        try:
            import wandb as wandb_module

            self.wandb = wandb_module
        except ImportError:
            print("WARNING: wandb not installed. Install with: pip install wandb")
            print("Continuing without WandB logging...")
            self.enabled = False
            return

        # Use offline mode when disabled (still logs locally, avoids needing guards everywhere)
        if not self.enabled:
            import os

            os.environ["WANDB_MODE"] = "offline"

        # Initialize wandb run
        try:
            self.run = self.wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                group=group,
                tags=tags or [],
                config=config or {},
                reinit="finish_previous",  # Allow multiple runs in same process
                mode="offline" if not self.enabled else "online",
            )
            # Define custom metrics to use generation as x-axis instead of global step
            # This avoids "step must be monotonically increasing" warnings when
            # processing multiple images (each resets generation to 0)
            self.wandb.define_metric("evolution/generation")
            self.wandb.define_metric("evolution/*", step_metric="evolution/generation")
        except Exception as e:
            print(f"WARNING: Failed to initialize WandB: {e}")
            print("Continuing without WandB logging...")
            self.enabled = False
            return

    def log_config(self, config: dict) -> None:
        """Log additional configuration parameters.

        Args:
            config: Dictionary of config parameters to log
        """
        if not self.run:
            return
        self.wandb.config.update(config)

    def log_image(
        self,
        key: str,
        image: Image.Image,
        caption: Optional[str] = None,
    ) -> None:
        """Log a single image to wandb.

        Args:
            key: Key for this image in wandb
            image: PIL Image to log
            caption: Optional caption for the image
        """
        if not self.run:
            return

        wandb_image = self.wandb.Image(image, caption=caption)
        self.wandb.log({key: wandb_image})

    def log_images(
        self,
        key: str,
        images: List[Image.Image],
        captions: Optional[List[str]] = None,
    ) -> None:
        """Log multiple images to wandb.

        Args:
            key: Key for this image set in wandb
            images: List of PIL Images to log
            captions: Optional captions (one per image)
        """
        if not self.run:
            return

        if captions is None:
            captions = [None] * len(images)

        wandb_images = [
            self.wandb.Image(img, caption=cap) for img, cap in zip(images, captions)
        ]
        self.wandb.log({key: wandb_images})

    def log_metric(self, key: str, value: float) -> None:
        """Log a single metric value.

        Args:
            key: Metric name
            value: Metric value
        """
        if not self.run:
            return
        self.wandb.log({key: value})

    def log_metrics(self, metrics: dict) -> None:
        """Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric_name -> value
        """
        if not self.run:
            return
        self.wandb.log(metrics)

    def log_table(self, key: str, table: "wandb.Table") -> None:
        """Log a wandb Table.

        Args:
            key: Table name
            table: wandb.Table instance
        """
        if not self.run:
            return
        self.wandb.log({key: table})

    def log_vlm_captioning_prompts(self, prompts: List[str]) -> None:
        """Log the VLM prompts used for caption generation.

        Args:
            prompts: List of prompts used
        """
        if not self.run:
            return

        # Log as config
        self.wandb.config.update({"vlm_captioning_prompts": prompts})

        # Also create a simple table for easy viewing
        table_data = [[i, prompt] for i, prompt in enumerate(prompts)]
        table = self.wandb.Table(columns=["prompt_id", "prompt"], data=table_data)
        self.log_table("vlm_captioning_prompts", table)

    def log_vlm_evolution_templates(self, templates: dict[str, str]) -> None:
        """Log the VLM prompts templates used for evolution.

        Args:
            templates: Dictionary of template names and templates
        """
        if not self.run:
            return

        # Also create a simple table for easy viewing
        table_data = [
            [key.replace("_", " ").title(), template]
            for key, template in templates.items()
        ]
        table = self.wandb.Table(columns=["Type", "Template"], data=table_data)
        self.log_table("vlm_evolution_templates", table)

    def log_initial_population(
        self,
        prompts: List[str],
        images: Optional[List[List[Image.Image]]] = None,
    ) -> None:
        """Log initial population of captions (and optionally their images).

        Args:
            prompts: List of initial prompts
            images: Optional list of image lists (one list per caption)
        """
        if not self.run:
            return

        # Create table
        columns = ["prompt_id", "prompt"]
        if images:
            columns.append("sample_image")
        table_data = []

        for i, prompt in enumerate(prompts):
            row = [i, prompt]
            if images and i < len(images):
                # Add first image from this prompt's images
                row.append(self.wandb.Image(images[i][0]))
            table_data.append(row)

        table = self.wandb.Table(columns=columns, data=table_data)
        self.log_table("initial_population", table)

    def log_evolution_step(
        self,
        generation: int,
        best_fitness: float,
        avg_fitness: float,
        best_prompt: str,
        population: Optional[List[str]] = None,
        images: Optional[List[Image.Image]] = None,
    ) -> None:
        """Log metrics and artifacts for one evolution generation.

        Args:
            generation: Generation number
            best_fitness: Best fitness in this generation
            avg_fitness: Average fitness across population
            best_prompt: Best prompt text
            population: Full population (optional)
            images: Generated images from best prompt (optional)
        """
        if not self.run:
            return

        # Log fitness metrics with generation as custom x-axis
        # (uses define_metric from __init__ to avoid monotonic step warnings)
        metrics = {
            "evolution/generation": generation,
            "evolution/best_fitness": best_fitness,
            "evolution/avg_fitness": avg_fitness,
        }

        self.wandb.log(metrics)

        # Log best prompt as text (summary for this generation)
        self.log_to_summary({f"gen_{generation}_best_prompt": best_prompt})

        # Log population captions as text
        if population:
            self.wandb.log({f"gen_{generation}_population_captions": population})

        # Optionally log images
        if images:
            for i, img in enumerate(images):
                wandb_image = self.wandb.Image(
                    img, caption=f"Gen {generation} best (seed {i})"
                )
                self.wandb.log({f"evolution/gen_{generation}_image_{i}": wandb_image})

    def log_to_summary(self, metrics: dict) -> None:
        """Log metrics to wandb summary.

        Args:
            metrics: Dictionary of metric_name -> value
        """
        if not self.run:
            return
        self.wandb.run.summary.update(metrics)

    def finish(self) -> None:
        """Finish the wandb run."""
        if not self.run:
            return

        # Print URL for user convenience
        print(f"\n{'=' * 80}")
        print(f"WandB run URL: {self.run.url}")
        print(f"{'=' * 80}\n")

        self.run.finish()
