"""Shared CLI argument groups for pipeline entry points."""

import argparse

# Canonical model choices — single source of truth
VLM_MODEL_CHOICES = [
    "qwen-3-vl",
    "qwen-3-vl-thinking",
    "qwen-2.5-vl",
    "gemma-3-12b",
]

DIFFUSION_MODEL_CHOICES = [
    "flux-klein",
    "sdxl-turbo",
    "sd3.5-turbo",
]

TEMPLATE_MODE_CHOICES = [
    "structured",
    "minimal",
]

SIMILARITY_MODEL_CHOICES = [
    "clip-cosine",
    "blip-cosine",
    "dreamsim",
    "openclip-siglip",
]


def add_model_args(
    parser: argparse.ArgumentParser,
    *,
    vlm_default: str = "qwen-3-vl",
    diffusion_default: str = "flux-klein",
    similarity_default: str = "clip-cosine",
) -> None:
    """Add model selection arguments.

    Args:
        parser: ArgumentParser to add arguments to
        vlm_default: Default VLM model
        diffusion_default: Default diffusion model
        similarity_default: Default similarity model
    """
    parser.add_argument(
        "--vlm-model",
        type=str,
        default=vlm_default,
        choices=VLM_MODEL_CHOICES,
        help=f"VLM model for caption generation (default: {vlm_default})",
    )
    parser.add_argument(
        "--diffusion-model",
        type=str,
        default=diffusion_default,
        choices=DIFFUSION_MODEL_CHOICES,
        help=f"Diffusion model for image generation (default: {diffusion_default})",
    )
    parser.add_argument(
        "--similarity-model",
        type=str,
        default=similarity_default,
        choices=SIMILARITY_MODEL_CHOICES,
        help=f"Model for similarity calculation (default: {similarity_default})",
    )
    parser.add_argument(
        "--template-mode",
        type=str,
        default="structured",
        choices=TEMPLATE_MODE_CHOICES,
        help="Evolution template set: structured (step-by-step reasoning) or minimal (task-only) (default: structured)",
    )
    parser.add_argument(
        "--init-template-mode",
        type=str,
        default=None,
        choices=TEMPLATE_MODE_CHOICES,
        help="Override template mode for initialization VLM call only (default: follows --template-mode)",
    )
    parser.add_argument(
        "--crossover-template-mode",
        type=str,
        default=None,
        choices=TEMPLATE_MODE_CHOICES,
        help="Override template mode for crossover VLM call only (default: follows --template-mode)",
    )
    parser.add_argument(
        "--mutation-template-mode",
        type=str,
        default=None,
        choices=TEMPLATE_MODE_CHOICES,
        help="Override template mode for mutation VLM call only (default: follows --template-mode)",
    )
    parser.add_argument(
        "--max-thinking-tokens",
        type=int,
        default=1024,
        help="Max thinking tokens for reasoning VLMs (qwen-3-vl-thinking). Ignored for other models. (default: 1024)",
    )
    parser.add_argument(
        "--export-reasoning",
        action="store_true",
        default=False,
        help="Export VLM reasoning alongside prompts. Adds <reasoning> tags to VLM output "
        "for verbalized init, crossover, and mutation. Adds ~150 tokens per VLM call.",
    )


def add_auxiliary_similarity_args(parser: argparse.ArgumentParser) -> None:
    """Add auxiliary similarity model arguments."""
    parser.add_argument(
        "--auxiliary-similarity-models",
        type=str,
        default=[],
        nargs="*",
        choices=SIMILARITY_MODEL_CHOICES,
        help="Additional similarity models for reporting, space-separated (default: [])",
    )


def add_diffusion_args(parser: argparse.ArgumentParser) -> None:
    """Add diffusion model parameter arguments."""
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="Number of inference steps for diffusion model (default: model-specific)",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Guidance scale for diffusion model (default: model-specific)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help="Width of generated images (default: model-specific, usually 1024)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help="Height of generated images (default: model-specific, usually 1024)",
    )


def add_wandb_args(parser: argparse.ArgumentParser) -> None:
    """Add WandB configuration arguments."""
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="prompt-inversion",
        help="WandB project name (default: prompt-inversion)",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="WandB entity (team/username) (default: your WandB default entity)",
    )
    parser.add_argument(
        "--wandb-group",
        type=str,
        default=None,
        help="WandB group name for organizing related runs. Auto-generated if not specified.",
    )
    parser.add_argument(
        "--wandb-tags",
        type=str,
        nargs="+",
        default=None,
        help="Tags for this WandB run (space-separated)",
    )
    parser.add_argument(
        "--disable-wandb",
        action="store_true",
        help="Disable WandB logging",
    )


def add_logging_args(parser: argparse.ArgumentParser) -> None:
    """Add conditional logging flag arguments."""
    parser.add_argument(
        "--log-images",
        action="store_true",
        help="Enable image logging to WandB (can be expensive/slow)",
    )


def add_memory_args(parser: argparse.ArgumentParser) -> None:
    """Add memory management arguments."""
    parser.add_argument(
        "--offload-to-cpu",
        action="store_true",
        default=False,
        help="Enable CPU offloading for models to reduce VRAM usage (slower). "
        "When enabled, the VLM is offloaded to CPU when not in use and "
        "FLUX-family diffusion models use enable_model_cpu_offload(). "
        "Off by default — all models stay on GPU for maximum speed.",
    )
