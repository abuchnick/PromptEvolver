"""Diffusion models for image generation."""

import warnings
from abc import ABC, abstractmethod
from typing import List

# Suppress noisy warnings from transformers sub-components loaded by diffusers
warnings.filterwarnings("ignore", message="`torch_dtype` is deprecated")
warnings.filterwarnings("ignore", message="You set `add_prefix_space`")

import torch
from diffusers import (
    AutoPipelineForText2Image,
    DiffusionPipeline,
    FluxPipeline,
    SanaPipeline,
    SanaSprintPipeline,
    StableDiffusion3Pipeline,
)
from PIL import Image


class BaseDiffusionModel(ABC):
    """Base class for diffusion models to generate images from text."""

    # Default parameters - to be overridden by subclasses
    DEFAULT_NUM_INFERENCE_STEPS: int = 50
    DEFAULT_GUIDANCE_SCALE: float = 7.5
    DEFAULT_WIDTH: int = 512
    DEFAULT_HEIGHT: int = 512
    SUPPORTS_NEGATIVE_PROMPT: bool = True

    def __init__(self, device: str = "cuda", offload: bool = False):
        """Initialize the diffusion model.

        Args:
            device: Device to run the model on ("cuda" or "cpu")
            offload: If True, use CPU offloading to reduce VRAM (slower).
                     If False (default), keep full model on GPU.
        """
        self.device = str(device)
        self.offload = offload
        if self.device == "cuda":
            self.torch_dtype = torch.bfloat16
        else:
            self.torch_dtype = torch.float32
        self.pipe = None
        self._initialize_model()

    @abstractmethod
    def _initialize_model(self):
        """Initialize the specific diffusion model pipeline."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name of the model."""
        pass

    def generate(
        self,
        prompt: str,
        seed: int = 42,
        num_inference_steps: int = None,
        guidance_scale: float = None,
        height: int = None,
        width: int = None,
        negative_prompt: str = None,
    ) -> Image.Image:
        """Generate an image from a text prompt.

        Delegates to generate_batch for a single prompt/seed pair.

        Args:
            prompt: Text prompt for image generation
            seed: Random seed for reproducibility
            num_inference_steps: Number of denoising steps
                (uses model default if None)
            guidance_scale: Guidance scale for classifier-free guidance
                (uses model default if None)
            height: Output image height (uses model default if None)
            width: Output image width (uses model default if None)
            negative_prompt: Optional negative prompt (what to avoid)

        Returns:
            Generated PIL Image
        """
        return self.generate_batch(
            prompts=[prompt],
            seeds=[seed],
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            negative_prompt=negative_prompt,
        )[0]

    def generate_batch(
        self,
        prompts: List[str],
        seeds: List[int],
        num_inference_steps: int = None,
        guidance_scale: float = None,
        height: int = None,
        width: int = None,
        negative_prompt: str = None,
    ) -> List[Image.Image]:
        """Generate multiple images from text prompts in a single batched call.

        Uses true batched generation via the diffusers pipeline. When all
        prompts are identical, collapses to a single prompt string with
        num_images_per_prompt to avoid redundant text encoding.

        Args:
            prompts: List of text prompts for image generation
            seeds: List of random seeds (one per prompt)
            num_inference_steps: Number of denoising steps
                (uses model default if None)
            guidance_scale: Guidance scale for classifier-free guidance
                (uses model default if None)
            height: Output image height (uses model default if None)
            width: Output image width (uses model default if None)
            negative_prompt: Optional negative prompt (what to avoid)

        Returns:
            List of generated PIL Images
        """
        if num_inference_steps is None:
            num_inference_steps = self.DEFAULT_NUM_INFERENCE_STEPS
        if guidance_scale is None:
            guidance_scale = self.DEFAULT_GUIDANCE_SCALE
        height = height or self.DEFAULT_HEIGHT
        width = width or self.DEFAULT_WIDTH

        generators = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]

        # Single-prompt optimization: encode text once, generate N images
        if len(set(prompts)) == 1:
            prompt = prompts[0]
            num_images_per_prompt = len(seeds)
        else:
            prompt = prompts
            num_images_per_prompt = len(seeds) // len(prompts)

        # Build kwargs, only include negative_prompt if supported and provided
        pipe_kwargs = dict(
            prompt=prompt,
            num_images_per_prompt=num_images_per_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            generator=generators,
        )
        if negative_prompt is not None and self.SUPPORTS_NEGATIVE_PROMPT:
            pipe_kwargs["negative_prompt"] = negative_prompt

        with torch.no_grad():
            result = self.pipe(**pipe_kwargs)

        return result.images


class SD35DiffusionModel(BaseDiffusionModel):
    """Stable Diffusion 3.5 Large model."""

    DEFAULT_NUM_INFERENCE_STEPS = 28
    DEFAULT_GUIDANCE_SCALE = 3.5
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024

    @property
    def model_name(self) -> str:
        return "sd3.5"

    def _initialize_model(self):
        """Initialize Stable Diffusion 3.5 model."""
        model_id = "stabilityai/stable-diffusion-3.5-large"
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        self.pipe.to(self.device)


class SD35MediumDiffusionModel(BaseDiffusionModel):
    """Stable Diffusion 3.5 Medium model."""

    DEFAULT_NUM_INFERENCE_STEPS = 40
    DEFAULT_GUIDANCE_SCALE = 4.5
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024

    @property
    def model_name(self) -> str:
        return "sd3.5-medium"

    def _initialize_model(self):
        """Initialize Stable Diffusion 3.5 Medium model."""
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            "stabilityai/stable-diffusion-3.5-medium",
            torch_dtype=self.torch_dtype,
        )
        self.pipe.to(self.device)


class SD35TurboDiffusionModel(BaseDiffusionModel):
    """Stable Diffusion 3.5 Large Turbo model."""

    DEFAULT_NUM_INFERENCE_STEPS = 4
    DEFAULT_GUIDANCE_SCALE = 0.0
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024

    @property
    def model_name(self) -> str:
        return "sd3.5-turbo"

    def _initialize_model(self):
        """Initialize Stable Diffusion 3.5 Large Turbo model."""
        self.pipe = StableDiffusion3Pipeline.from_pretrained(
            "stabilityai/stable-diffusion-3.5-large-turbo",
            torch_dtype=self.torch_dtype,
        )
        self.pipe.to(self.device)


class FluxDiffusionModel(BaseDiffusionModel):
    """FLUX.1-dev model."""

    DEFAULT_NUM_INFERENCE_STEPS = 50
    DEFAULT_GUIDANCE_SCALE = 3.5
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024

    @property
    def model_name(self) -> str:
        return "flux"

    def _initialize_model(self):
        """Initialize FLUX model."""
        model_id = "black-forest-labs/FLUX.1-dev"
        self.pipe = FluxPipeline.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        if self.device == "cuda" and self.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)


class FluxSchnellDiffusionModel(BaseDiffusionModel):
    """FLUX.1-schnell model (fast, 1-4 step distilled)."""

    DEFAULT_NUM_INFERENCE_STEPS = 4
    DEFAULT_GUIDANCE_SCALE = 0.0
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024
    SUPPORTS_NEGATIVE_PROMPT = False

    @property
    def model_name(self) -> str:
        return "flux-schnell"

    def _initialize_model(self):
        """Initialize FLUX.1-schnell model."""
        model_id = "black-forest-labs/FLUX.1-schnell"
        self.pipe = FluxPipeline.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        if self.device == "cuda" and self.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)

    def generate_batch(
        self,
        prompts: List[str],
        seeds: List[int],
        num_inference_steps: int = None,
        guidance_scale: float = None,
        height: int = None,
        width: int = None,
        negative_prompt: str = None,
    ) -> List[Image.Image]:
        """Generate images with max_sequence_length=256 (schnell limit)."""
        if num_inference_steps is None:
            num_inference_steps = self.DEFAULT_NUM_INFERENCE_STEPS
        if guidance_scale is None:
            guidance_scale = self.DEFAULT_GUIDANCE_SCALE
        height = height or self.DEFAULT_HEIGHT
        width = width or self.DEFAULT_WIDTH

        generators = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]

        if len(set(prompts)) == 1:
            prompt = prompts[0]
            num_images_per_prompt = len(seeds)
        else:
            prompt = prompts
            num_images_per_prompt = len(seeds) // len(prompts)

        with torch.no_grad():
            result = self.pipe(
                prompt=prompt,
                num_images_per_prompt=num_images_per_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                height=height,
                width=width,
                max_sequence_length=256,
                generator=generators,
            )

        return result.images


class FluxKleinDiffusionModel(BaseDiffusionModel):
    """FLUX.2-klein-4B model (compact, fast, Apache-2.0)."""

    DEFAULT_NUM_INFERENCE_STEPS = 4
    DEFAULT_GUIDANCE_SCALE = 1.0
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024
    SUPPORTS_NEGATIVE_PROMPT = False

    @property
    def model_name(self) -> str:
        return "flux-klein"

    def _initialize_model(self):
        """Initialize FLUX.2-klein-4B model."""
        from diffusers import Flux2KleinPipeline

        model_id = "black-forest-labs/FLUX.2-klein-4B"
        self.pipe = Flux2KleinPipeline.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
        )
        if self.device == "cuda" and self.offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.device)


class SanaDiffusionModel(BaseDiffusionModel):
    """SANA 1600M model (supports 1024px and 512px variants)."""

    DEFAULT_NUM_INFERENCE_STEPS = 20
    DEFAULT_GUIDANCE_SCALE = 4.5

    def __init__(self, device: str = "cuda", variant: str = "1024"):
        self._variant = variant
        if variant == "512":
            self._model_id = "Efficient-Large-Model/Sana_1600M_512px_diffusers"
            self.DEFAULT_WIDTH = 512
            self.DEFAULT_HEIGHT = 512
        else:
            self._model_id = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
            self.DEFAULT_WIDTH = 1024
            self.DEFAULT_HEIGHT = 1024
        super().__init__(device=device)

    @property
    def model_name(self) -> str:
        if self._variant == "512":
            return "sana512"
        return "sana"

    def _initialize_model(self):
        """Initialize SANA model."""
        self.pipe = SanaPipeline.from_pretrained(
            self._model_id,
            variant="fp16",
            torch_dtype=torch.float16,
        )
        self.pipe.to(self.device)
        self.pipe.vae.to(torch.bfloat16)
        self.pipe.text_encoder.to(torch.bfloat16)


class Sana15DiffusionModel(BaseDiffusionModel):
    """SANA 1.5 1.6B model (1024px)."""

    DEFAULT_NUM_INFERENCE_STEPS = 20
    DEFAULT_GUIDANCE_SCALE = 4.5
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024

    @property
    def model_name(self) -> str:
        return "sana1.5"

    def _initialize_model(self):
        """Initialize SANA 1.5 model."""
        self.pipe = SanaPipeline.from_pretrained(
            "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
            torch_dtype=torch.bfloat16,
        )
        self.pipe.to(self.device)
        self.pipe.text_encoder.to(torch.bfloat16)


class SanaSprintDiffusionModel(BaseDiffusionModel):
    """SANA Sprint model (supports 1.6B and 0.6B variants)."""

    DEFAULT_NUM_INFERENCE_STEPS = 2
    DEFAULT_GUIDANCE_SCALE = 4.5
    DEFAULT_WIDTH = 1024
    DEFAULT_HEIGHT = 1024
    SUPPORTS_NEGATIVE_PROMPT = False

    def __init__(self, device: str = "cuda", variant: str = "1.6b"):
        self._variant = variant
        if variant == "0.6b":
            self._model_id = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers"
        else:
            self._model_id = "Efficient-Large-Model/Sana_Sprint_1.6B_1024px_diffusers"
        super().__init__(device=device)

    @property
    def model_name(self) -> str:
        if self._variant == "0.6b":
            return "sana-sprint-0.6b"
        return "sana-sprint"

    def _initialize_model(self):
        """Initialize SANA Sprint model."""
        self.pipe = SanaSprintPipeline.from_pretrained(
            self._model_id,
            torch_dtype=torch.bfloat16,
        )
        self.pipe.to(self.device)


class QwenImageDiffusionModel(BaseDiffusionModel):
    """Qwen-Image text-to-image generation model.

    Uses true_cfg_scale (not guidance_scale) as recommended by the model card.
    Supports complex text rendering, image editing, and diverse artistic styles.
    """

    DEFAULT_NUM_INFERENCE_STEPS = 50
    DEFAULT_GUIDANCE_SCALE = 4.0  # maps to true_cfg_scale
    DEFAULT_WIDTH = 1328
    DEFAULT_HEIGHT = 1328

    @property
    def model_name(self) -> str:
        return "qwen-image"

    def _initialize_model(self):
        """Initialize Qwen-Image model."""
        self.pipe = DiffusionPipeline.from_pretrained(
            "Qwen/Qwen-Image",
            torch_dtype=torch.bfloat16,
        )
        self.pipe.to(self.device)

    def generate_batch(
        self,
        prompts: List[str],
        seeds: List[int],
        num_inference_steps: int = None,
        guidance_scale: float = None,
        height: int = None,
        width: int = None,
        negative_prompt: str = None,
    ) -> List[Image.Image]:
        """Generate images using Qwen-Image (passes guidance_scale as true_cfg_scale)."""
        if num_inference_steps is None:
            num_inference_steps = self.DEFAULT_NUM_INFERENCE_STEPS
        if guidance_scale is None:
            guidance_scale = self.DEFAULT_GUIDANCE_SCALE
        height = height or self.DEFAULT_HEIGHT
        width = width or self.DEFAULT_WIDTH
        # Model card uses " " (single space) when no negative prompt is desired
        neg_prompt = negative_prompt if negative_prompt is not None else " "

        generators = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]

        if len(set(prompts)) == 1:
            prompt = prompts[0]
            num_images_per_prompt = len(seeds)
        else:
            prompt = prompts
            num_images_per_prompt = len(seeds) // len(prompts)

        with torch.no_grad():
            result = self.pipe(
                prompt=prompt,
                negative_prompt=neg_prompt,
                num_images_per_prompt=num_images_per_prompt,
                num_inference_steps=num_inference_steps,
                true_cfg_scale=guidance_scale,
                height=height,
                width=width,
                generator=generators,
            )

        return result.images


class SDXLTurboDiffusionModel(BaseDiffusionModel):
    """SDXL Turbo model (1-step distilled, no guidance)."""

    DEFAULT_NUM_INFERENCE_STEPS = 1
    DEFAULT_GUIDANCE_SCALE = 0.0
    DEFAULT_WIDTH = 512
    DEFAULT_HEIGHT = 512
    SUPPORTS_NEGATIVE_PROMPT = False

    @property
    def model_name(self) -> str:
        return "sdxl-turbo"

    def _initialize_model(self):
        """Initialize SDXL Turbo model."""
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sdxl-turbo",
            torch_dtype=torch.float16,
            variant="fp16",
        )
        self.pipe.to(self.device)


def _get_api_model(class_name: str, device: str, **kwargs) -> BaseDiffusionModel:
    """Lazy-import helper for API-based models (avoids importing openai/google-genai at module level)."""
    from .diffusion_api import GeminiImageModel, OpenAIImageModel

    cls = {"OpenAIImageModel": OpenAIImageModel, "GeminiImageModel": GeminiImageModel}[
        class_name
    ]
    return cls(device=device, **kwargs)


def get_diffusion_model(
    model_name: str, device: str = "cuda", offload: bool = False
) -> BaseDiffusionModel:
    """Factory function to create a diffusion model instance.

    Args:
        model_name: Name of the model
        device: Device to run the model on ("cuda" or "cpu")
        offload: If True, use CPU offloading to reduce VRAM (slower).

    Returns:
        Instance of the requested diffusion model

    Raises:
        ValueError: If model_name is not recognized
    """
    # Active models
    models = {
        "sd3.5": lambda: SD35DiffusionModel(device=device),
        "sd3.5-medium": lambda: SD35MediumDiffusionModel(device=device),
        "sd3.5-turbo": lambda: SD35TurboDiffusionModel(device=device),
        "flux": lambda: FluxDiffusionModel(device=device, offload=offload),
        "flux-schnell": lambda: FluxSchnellDiffusionModel(device=device, offload=offload),
        "flux-klein": lambda: FluxKleinDiffusionModel(device=device, offload=offload),
        "sana": lambda: SanaDiffusionModel(device=device, variant="1024"),
        "sana512": lambda: SanaDiffusionModel(device=device, variant="512"),
        "sana1.5": lambda: Sana15DiffusionModel(device=device),
        "sana-sprint": lambda: SanaSprintDiffusionModel(device=device, variant="1.6b"),
        "sana-sprint-0.6b": lambda: SanaSprintDiffusionModel(
            device=device, variant="0.6b"
        ),
        "sdxl-turbo": lambda: SDXLTurboDiffusionModel(device=device),
        "qwen-image": lambda: QwenImageDiffusionModel(device=device),
        # API-based models (lazy-imported to avoid requiring openai/google-genai)
        "gpt-image-1": lambda: _get_api_model("OpenAIImageModel", device),
        "nano-banana": lambda: _get_api_model(
            "GeminiImageModel", device, model_id="gemini-2.5-flash-image"
        ),
        "nano-banana-pro": lambda: _get_api_model(
            "GeminiImageModel", device, model_id="gemini-3-pro-image-preview"
        ),
    }

    factory = models.get(model_name)

    # Deprecated models (lazy import)
    if factory is None:
        _deprecated_keys = {"sdxl", "sdxl-refiner", "sd1.5", "sd2.1"}
        if model_name in _deprecated_keys:
            import warnings
            from .diffusion_deprecated import (
                SD15DiffusionModel,
                SD21DiffusionModel,
                SDXLDiffusionModel,
                SDXLRefinerDiffusionModel,
            )
            warnings.warn(
                f"Diffusion model '{model_name}' is deprecated. See diffusion_deprecated.py.",
                DeprecationWarning,
                stacklevel=2,
            )
            _dep_map = {
                "sdxl": lambda: SDXLDiffusionModel(device=device),
                "sdxl-refiner": lambda: SDXLRefinerDiffusionModel(device=device),
                "sd1.5": lambda: SD15DiffusionModel(device=device),
                "sd2.1": lambda: SD21DiffusionModel(device=device),
            }
            factory = _dep_map[model_name]

    if factory is None:
        all_keys = list(models.keys()) + ["sdxl", "sdxl-refiner", "sd1.5", "sd2.1"]
        raise ValueError(
            f"Unknown diffusion model: {model_name}. Available models: {', '.join(all_keys)}"
        )
    return factory()


# Backward compatibility alias
class DiffusionGenerator:
    """Backward compatibility wrapper for the old API."""

    def __new__(cls, model_name: str = "sd3.5", device: str = "cuda", offload: bool = False):
        return get_diffusion_model(model_name, device, offload=offload)


# Backward-compat re-exports of deprecated classes (lazy, triggers DeprecationWarning)
def __getattr__(name):
    _deprecated_classes = {
        "SDXLDiffusionModel", "SDXLRefinerDiffusionModel",
        "SD15DiffusionModel", "SD21DiffusionModel",
    }
    if name in _deprecated_classes:
        import warnings
        from . import diffusion_deprecated
        warnings.warn(
            f"{name} is deprecated. Import from models.diffusion_deprecated instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(diffusion_deprecated, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
