"""Vision-Language Models for caption generation."""

import logging
from abc import ABC, abstractmethod
from typing import List

import torch
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    Blip2ForConditionalGeneration,
    Blip2Processor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
)
try:
    from transformers import Gemma3ForConditionalGeneration
except ImportError:  # transformers < 4.50
    Gemma3ForConditionalGeneration = None

from evolution.templates import (
    REASONING_TOKEN_BUDGET,
    extract_all_reasoning,
    extract_prompt,
    extract_prompts_with_probs,
    extract_reasoning,
    get_templates,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def _truncate_to_clip_limit(text: str, max_tokens: int = 75) -> str:
    """Truncate text to fit within CLIP's 77-token sequence limit.

    CLIP uses 77 tokens total (BOS + content + EOS), so max content tokens = 75.
    Uses lazy-loaded tokenizer to avoid startup overhead.
    """
    if not hasattr(_truncate_to_clip_limit, "_tokenizer"):
        from transformers import CLIPTokenizer

        _truncate_to_clip_limit._tokenizer = CLIPTokenizer.from_pretrained(
            "openai/clip-vit-base-patch32"
        )

    tokenizer = _truncate_to_clip_limit._tokenizer
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    if len(token_ids) <= max_tokens:
        return text

    # Truncate and decode back to text
    truncated = tokenizer.decode(
        token_ids[:max_tokens], skip_special_tokens=True
    ).strip()
    removed = tokenizer.decode(token_ids[max_tokens:], skip_special_tokens=True).strip()
    logger.debug(
        "CLIP truncation: %d -> %d tokens. Removed: '%s'",
        len(token_ids),
        max_tokens,
        removed,
    )
    return truncated


class BaseVLMCaptioner(ABC):
    """Base class for VLM models to generate image captions."""

    # Subclasses using device_map="auto" should set this to True
    uses_device_map_auto: bool = False

    def __init__(
        self,
        device: str = "cuda",
        template_mode: str = "structured",
        init_template_mode: str = None,
        crossover_template_mode: str = None,
        mutation_template_mode: str = None,
        export_reasoning: bool = False,
    ):
        """Initialize the VLM captioner.

        Args:
            device: Device to run the model on ("cuda" or "cpu")
            template_mode: Template set to use — "structured" or "minimal"
            init_template_mode: Override template mode for initialization calls only
            crossover_template_mode: Override template mode for crossover calls only
            mutation_template_mode: Override template mode for mutation calls only
            export_reasoning: If True, request <reasoning> tags from VLM and capture them
        """
        self.device = device
        self.template_mode = template_mode
        self.export_reasoning = export_reasoning
        self._templates = get_templates(template_mode)

        # Per-call template overrides (default to global template_mode)
        self.init_template_mode = init_template_mode or template_mode
        self.crossover_template_mode = crossover_template_mode or template_mode
        self.mutation_template_mode = mutation_template_mode or template_mode
        self._init_templates = get_templates(self.init_template_mode, reasoning=export_reasoning)
        self._crossover_templates = get_templates(self.crossover_template_mode, reasoning=export_reasoning)
        self._mutation_templates = get_templates(self.mutation_template_mode, reasoning=export_reasoning)

        # Reasoning sideband: populated after each VLM call when export_reasoning=True
        self._last_reasoning: list[str] = []

        # Compute counters (reset per-image by the pipeline). Track total
        # output tokens emitted by this VLM and number of generate() calls.
        self._total_output_tokens: int = 0
        self._total_vlm_calls: int = 0

        # Active system prompt for per-call template mode support
        self._active_system_prompt = None
        if self.device == "cuda":
            self.torch_dtype = torch.float16
        else:
            self.torch_dtype = torch.float32
        self.model = None
        self.processor = None
        self._initialize_model()
        # Only move to device if model doesn't use device_map="auto"
        if not self.uses_device_map_auto:
            self.model.to(self.device)
        self.model.eval()

    def _get_system_prompt(self) -> str:
        """Get the active system prompt for the current VLM call.

        Returns per-call system prompt if set, otherwise global default.
        """
        return self._active_system_prompt or self._templates["system"]

    def offload_to_cpu(self):
        """Move model to CPU to free GPU VRAM."""
        if self.model is not None:
            self.model.to("cpu")
            torch.cuda.empty_cache()

    def reload_to_device(self):
        """Move model back to the original device."""
        if self.model is not None:
            self.model.to(self.device)

    @abstractmethod
    def _initialize_model(self):
        """Initialize the specific VLM model and processor."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name of the model."""
        pass

    @abstractmethod
    def generate_prompts(
        self,
        image: Image.Image,
        task_prompt: str = "Describe this image:",
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
    ) -> List[str]:
        """Generate prompt variants for an image.

        Args:
            image: PIL Image
            task_prompt: Text prompt for prompt generation
            num_variants: Number of prompt variants to generate
            temperature: Sampling temperature
            max_length: Maximum prompt length

        Returns:
            List of prompt strings
        """
        pass

    def _generate_raw(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        **kwargs,
    ) -> List[str]:
        """Generate raw VLM output without post-processing.

        Default implementation delegates to generate_prompts(), which is
        correct for models that don't apply extraction. Subclasses that
        do post-processing in generate_prompts() (e.g. Qwen3VLCaptioner)
        should override this to return unprocessed text.
        """
        return self.generate_prompts(
            image, task_prompt, num_variants, temperature, **kwargs
        )

    def generate_diffusion_prompts(
        self,
        image: Image.Image,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
        use_verbalized: bool = True,
    ) -> List[str]:
        """Generate diffusion prompts for an image.

        Args:
            image: PIL Image
            num_variants: Number of prompt variants to generate
            temperature: Sampling temperature
            max_length: Maximum prompt length (unused, kept for compatibility)
            use_verbalized: If True, use verbalized sampling for diverse prompts

        Returns:
            List of prompt strings
        """
        self._active_system_prompt = self._init_templates["system"]
        try:
            if use_verbalized and num_variants > 1:
                prompts = self.generate_diffusion_prompts_verbalized(
                    image, num_variants=num_variants, temperature=temperature
                )
            else:
                prompt = self._init_templates["initial_generation"]
                prompts = self.generate_prompts(
                    image,
                    task_prompt=prompt,
                    num_variants=num_variants,
                    temperature=temperature,
                    max_new_tokens=256,
                )
        finally:
            self._active_system_prompt = None

        return [_truncate_to_clip_limit(p) for p in prompts]

    def generate_diffusion_prompts_verbalized(
        self,
        image: Image.Image,
        num_variants: int = 5,
        temperature: float = 0.7,
    ) -> List[str]:
        """Generate diverse diffusion prompts using verbalized sampling.

        Uses a single VLM call to generate multiple diverse prompts,
        each emphasizing different aspects of the image.

        Args:
            image: PIL Image
            num_variants: Number of prompt variants to request
            temperature: Sampling temperature

        Returns:
            List of prompt strings (may be fewer than num_variants if parsing fails)
        """
        task_prompt = self._init_templates["initial_generation_verbalized"].format(
            n=num_variants
        )

        # ~120 VLM tokens per prompt (text + XML tags + probability)
        tokens_per_prompt = 120
        if self.export_reasoning:
            tokens_per_prompt += REASONING_TOKEN_BUDGET
        max_tokens = num_variants * tokens_per_prompt

        results = self._generate_raw(
            image,
            task_prompt=task_prompt,
            num_variants=1,  # Single generation containing multiple prompts
            temperature=temperature,
            top_p=0.9,  # Broader than default to encourage diversity across N prompts
            top_k=30,
            max_new_tokens=max_tokens,
        )

        raw_response = results[0] if results else ""

        # Extract reasoning if enabled
        if self.export_reasoning:
            self._last_reasoning = extract_all_reasoning(raw_response)[:num_variants]
        else:
            self._last_reasoning = []

        # Extract prompts with probabilities
        prompts_with_probs = extract_prompts_with_probs(raw_response)

        if prompts_with_probs:
            # Return just the prompts, capped at requested count
            return [p for p, _ in prompts_with_probs][:num_variants]

        # Fallback: return whatever we got
        extracted = extract_prompt(raw_response)
        return [extracted] if extracted else []

    def crossover_prompts(
        self,
        image: Image.Image,
        prompt_1: str,
        prompt_2: str,
        temperature: float = 0.7,
    ) -> str:
        """Generate offspring by combining two parent prompts.

        Args:
            image: PIL Image (provides visual context for combination)
            prompt_1: First parent prompt
            prompt_2: Second parent prompt
            temperature: Sampling temperature for generation

        Returns:
            Combined prompt string
        """
        self._active_system_prompt = self._crossover_templates["system"]
        try:
            prompt = self._crossover_templates["crossover"].format(
                prompt_1=prompt_1, prompt_2=prompt_2
            )
            gen_kwargs = {}
            if self.export_reasoning:
                gen_kwargs["max_new_tokens"] = 128 + REASONING_TOKEN_BUDGET
            result = self.generate_prompts(
                image, task_prompt=prompt, num_variants=1, temperature=temperature,
                **gen_kwargs,
            )[0]
        finally:
            self._active_system_prompt = None
        return _truncate_to_clip_limit(result)

    def mutate_prompt(
        self,
        image: Image.Image,
        prompt: str,
        temperature: float = 0.9,
    ) -> str:
        """Mutate a prompt to create a variation.

        Args:
            image: PIL Image (provides visual context for mutation). Pass None
                for image-blind mode — the operator refines on text only.
            prompt: Prompt to mutate
            temperature: Sampling temperature (higher for more diversity)

        Returns:
            Mutated prompt string
        """
        self._active_system_prompt = self._mutation_templates["system"]
        try:
            task_prompt = self._mutation_templates["mutation"].format(prompt=prompt)
            gen_kwargs = dict(top_p=0.95, top_k=40)
            if self.export_reasoning:
                gen_kwargs["max_new_tokens"] = 128 + REASONING_TOKEN_BUDGET
            result = self.generate_prompts(
                image,
                task_prompt=task_prompt,
                num_variants=1,
                temperature=temperature,
                **gen_kwargs,
            )[0]
        finally:
            self._active_system_prompt = None
        return _truncate_to_clip_limit(result)

    def refine_prompt(
        self,
        target_image,
        current_prompt: str,
        current_render,
        temperature: float = 0.7,
    ) -> str:
        """Refine a prompt for the single-trajectory iterative-VLM baseline.

        Args:
            target_image: Target image to reconstruct (PIL or None for image-blind).
            current_prompt: The current best prompt.
            current_render: The current best rendering (PIL or None for image-blind).
            temperature: Sampling temperature.

        Returns:
            Refined prompt string.

        When both target_image and current_render are None, the operator runs
        in image-blind mode and refines on prompt text alone (used for the
        2x2 image-conditioning ablation).
        """
        self._active_system_prompt = self._templates["system"]
        try:
            task_prompt = self._templates["refine"].format(prompt=current_prompt)
            images = [img for img in (target_image, current_render) if img is not None]
            gen_kwargs = dict(top_p=0.9, top_k=30, max_new_tokens=256)
            if self.export_reasoning:
                gen_kwargs["max_new_tokens"] += REASONING_TOKEN_BUDGET
            result = self.generate_prompts(
                images if images else None,
                task_prompt=task_prompt,
                num_variants=1,
                temperature=temperature,
                **gen_kwargs,
            )[0]
        finally:
            self._active_system_prompt = None
        return _truncate_to_clip_limit(result)

    def crossover_prompts_batch(
        self,
        image: Image.Image,
        base_prompt: str,
        partners: List[str],
        temperature: float = 0.7,
    ) -> List[str]:
        """Generate crossover children from one base prompt × N partners in a single VLM call.

        Uses verbalized sampling to produce one child per partner.

        Args:
            image: PIL Image (provides visual context)
            base_prompt: The base prompt to cross with each partner
            partners: List of partner prompts
            temperature: Sampling temperature

        Returns:
            List of crossover child prompts (one per partner)
        """
        self._active_system_prompt = self._crossover_templates["system"]
        try:
            n = len(partners)
            partners_section = "\n".join(
                f'Partner {i + 1}: "{p}"' for i, p in enumerate(partners)
            )
            task_prompt = self._crossover_templates["crossover_verbalized"].format(
                n=n,
                base_prompt=base_prompt,
                partners_section=partners_section,
            )
            max_tokens = n * 120

            results = self._generate_raw(
                image,
                task_prompt=task_prompt,
                num_variants=1,
                temperature=temperature,
                max_new_tokens=max_tokens,
            )
            raw_response = results[0] if results else ""
            prompts_with_probs = extract_prompts_with_probs(raw_response)

            if prompts_with_probs:
                children = [_truncate_to_clip_limit(p) for p, _ in prompts_with_probs][
                    :n
                ]
            else:
                extracted = extract_prompt(raw_response)
                children = [_truncate_to_clip_limit(extracted)] if extracted else []

            if len(children) < n:
                logger.warning(
                    "crossover_prompts_batch: requested %d children, got %d",
                    n,
                    len(children),
                )
            return children
        finally:
            self._active_system_prompt = None

    def mutate_prompt_batch(
        self,
        image: Image.Image,
        prompt: str,
        num_variants: int = 4,
        temperature: float = 0.9,
    ) -> List[str]:
        """Generate N mutations of a prompt in a single VLM call.

        Uses verbalized sampling for diverse mutations.

        Args:
            image: PIL Image (provides visual context)
            prompt: Prompt to mutate
            num_variants: Number of mutations to produce
            temperature: Sampling temperature (higher for more diversity)

        Returns:
            List of mutated prompt strings
        """
        self._active_system_prompt = self._mutation_templates["system"]
        try:
            task_prompt = self._mutation_templates["mutation_verbalized"].format(
                n=num_variants,
                prompt=prompt,
            )
            max_tokens = num_variants * 120

            results = self._generate_raw(
                image,
                task_prompt=task_prompt,
                num_variants=1,
                temperature=temperature,
                top_p=0.95,
                top_k=40,
                max_new_tokens=max_tokens,
            )
            raw_response = results[0] if results else ""
            prompts_with_probs = extract_prompts_with_probs(raw_response)

            if prompts_with_probs:
                mutations = [_truncate_to_clip_limit(p) for p, _ in prompts_with_probs][
                    :num_variants
                ]
            else:
                extracted = extract_prompt(raw_response)
                mutations = [_truncate_to_clip_limit(extracted)] if extracted else []

            if len(mutations) < num_variants:
                logger.warning(
                    "mutate_prompt_batch: requested %d mutations, got %d",
                    num_variants,
                    len(mutations),
                )
            return mutations
        finally:
            self._active_system_prompt = None

    def differential_evolution_prompt(
        self,
        image: Image.Image,
        prompt_a: str,
        prompt_b: str,
        prompt_c: str,
        temperature: float = 0.7,
    ) -> str:
        """Generate new prompt using differential evolution strategy.

        Combines differences between prompt_a and prompt_b, applied to prompt_c (base prompt) to create a new prompt.

        Args:
            image: PIL Image (provides visual context)
            prompt_a: First prompt for difference computation
            prompt_b: Second prompt for difference computation
            prompt_c: Base prompt to apply differences to
            temperature: Sampling temperature

        Returns:
            New prompt string
        """
        prompt = self._templates["de"].format(
            prompt_a=prompt_a, prompt_b=prompt_b, prompt_c=prompt_c
        )
        result = self.generate_prompts(
            image, task_prompt=prompt, num_variants=1, temperature=temperature
        )[0]
        return _truncate_to_clip_limit(result)

    def get_last_reasoning(self) -> list[str]:
        """Return reasoning strings from the last VLM call.

        Only populated when ``export_reasoning=True`` and the last call
        used a reasoning-enabled template.  Returns an empty list otherwise.
        """
        return self._last_reasoning

    # --- Per-image compute instrumentation -------------------------------
    def reset_compute_counters(self) -> None:
        """Reset per-image VLM compute counters (output tokens, call count)."""
        self._total_output_tokens = 0
        self._total_vlm_calls = 0

    def get_total_output_tokens(self) -> int:
        return self._total_output_tokens

    def get_total_vlm_calls(self) -> int:
        return self._total_vlm_calls

    def _record_generation(self, trimmed_outputs) -> None:
        """Add token counts from trimmed generation outputs to the counters.

        Args:
            trimmed_outputs: iterable of 1D tensors (one per variant), each
                already sliced to remove the input prefix. Each tensor's
                last-dim length is counted as that variant's output tokens.

        Counts each generate()-batch as a single "VLM call" (regardless of
        how many variants it returned in one forward pass), to match how
        operators logically wrap one forward pass per crossover/mutation/
        refine action.
        """
        for t in trimmed_outputs:
            try:
                self._total_output_tokens += int(t.shape[-1])
            except Exception:
                pass
        self._total_vlm_calls += 1

    def get_evolution_templates(self) -> dict[str, str]:
        """Get the evolution templates for the VLM model."""
        return {
            **self._templates,
            "template_mode": self.template_mode,
            "init_template_mode": self.init_template_mode,
            "crossover_template_mode": self.crossover_template_mode,
            "mutation_template_mode": self.mutation_template_mode,
        }


class BLIP2Captioner(BaseVLMCaptioner):
    """BLIP-2 captioner model."""

    uses_device_map_auto = True

    @property
    def model_name(self) -> str:
        return "blip2"

    def _initialize_model(self):
        """Initialize BLIP-2 model."""
        model_id = "Salesforce/blip2-opt-2.7b"
        self.processor = Blip2Processor.from_pretrained(model_id, use_fast=True)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_id,
            dtype=self.torch_dtype,
            device_map="auto",
        )

    def generate_prompts(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
    ) -> List[str]:
        """Generate caption variants for an image."""
        captions = []

        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt").to(
                self.device,
                self.torch_dtype,
            )

            for _ in range(num_variants):
                generated_ids = self.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.9,
                    max_length=max_length,
                    num_return_sequences=1,
                )
                caption = self.processor.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0].strip()
                captions.append(caption)

        return captions


class QwenVLChatCaptioner(BaseVLMCaptioner):
    """Qwen-VL-Chat model."""

    @property
    def model_name(self) -> str:
        return "qwen-vl-chat"

    def _initialize_model(self):
        """Initialize Qwen-VL model."""
        model_id = "Qwen/Qwen-VL-Chat"
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=self.torch_dtype,
            trust_remote_code=True,
        )

    def generate_prompts(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
    ) -> List[str]:
        """Generate caption variants for an image."""
        captions = []

        with torch.no_grad():
            query = self.processor.from_list_format(
                [
                    {"image": image},
                    {"text": task_prompt},
                ]
            )

            inputs = self.processor(query, return_tensors="pt").to(self.device)

            for _ in range(num_variants):
                generated_ids = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                )
                caption = self.processor.decode(
                    generated_ids[0], skip_special_tokens=True
                ).strip()
                captions.append(caption)

        return captions


class Qwen25VLInstructCaptioner(BaseVLMCaptioner):
    """Qwen2.5-VL-7B-Instruct model."""

    uses_device_map_auto = True

    @property
    def model_name(self) -> str:
        return "qwen-2.5-vl"

    def _initialize_model(self):
        """Initialize Qwen2.5-VL-7B-Instruct model."""
        model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )

    @torch.no_grad()
    def _generate_raw(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        **kwargs,
    ) -> List[str]:
        """Generate raw VLM output without extraction."""
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": self._get_system_prompt()},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": task_prompt},
                ],
            },
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=[image],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        output_text = []
        for _ in range(num_variants):
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=kwargs.get("max_new_tokens", 128),
                top_p=kwargs.get("top_p", 0.8),
                top_k=kwargs.get("top_k", 20),
                temperature=temperature,
            )
            trimmed = generated_ids[0][inputs.input_ids.shape[1]:]
            self._record_generation([trimmed])
            decoded = self.processor.decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            output_text.append(decoded)
        return output_text

    @torch.no_grad()
    def generate_prompts(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
        **generation_kwargs,
    ) -> List[str]:
        """Generate diffusion prompts for an image."""
        raw = self._generate_raw(
            image, task_prompt, num_variants, temperature, **generation_kwargs
        )
        if self.export_reasoning:
            self._last_reasoning = [extract_reasoning(r) for r in raw]
        else:
            self._last_reasoning = []
        return [extract_prompt(r) for r in raw]


class Qwen3VLCaptioner(BaseVLMCaptioner):
    """Qwen3-VL-8B-Instruct model."""

    uses_device_map_auto = True

    @property
    def model_name(self) -> str:
        return "qwen-3-vl"

    def _initialize_model(self):
        """Initialize Qwen3-VL-8B-Instruct model."""
        model_id = "Qwen/Qwen3-VL-8B-Instruct"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )

    @torch.no_grad()
    def _generate_raw(
        self,
        image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        **kwargs,
    ) -> List[str]:
        """Generate raw VLM output without extraction.

        ``image`` may be a single PIL Image, a list of PIL Images (multi-image
        prompts, e.g. refine_prompt with target + current rendering), or None
        (image-blind mode for ablations).
        """
        if image is None:
            images_list = []
        elif isinstance(image, list):
            images_list = list(image)
        else:
            images_list = [image]

        user_content = [
            {"type": "image", "image": img} for img in images_list
        ]
        user_content.append({"type": "text", "text": task_prompt})

        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": self._get_system_prompt()},
                ],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=kwargs.get("max_new_tokens", 128),
            top_p=kwargs.get("top_p", 0.8),
            top_k=kwargs.get("top_k", 20),
            temperature=temperature,
            num_return_sequences=num_variants,
        )
        input_len = inputs.input_ids.shape[1]
        generated_ids_trimmed = [out_ids[input_len:] for out_ids in generated_ids]
        self._record_generation(generated_ids_trimmed)
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text

    @torch.no_grad()
    def generate_prompts(
        self,
        image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
        **generation_kwargs,
    ) -> List[str]:
        """Generate diffusion prompts for an image (or list of images, or text-only).

        Args:
            image: PIL Image, list of PIL Images, or None (text-only).
            task_prompt: Text prompt for prompt generation
            num_variants: Number of prompt variants to generate
            temperature: Sampling temperature
            max_length: Maximum prompt length
            **generation_kwargs: Additional generation parameters (top_p, top_k, etc.)
                Defaults: top_p=0.8, top_k=20

        Returns:
            List of extracted prompt strings
        """
        raw = self._generate_raw(
            image, task_prompt, num_variants, temperature, **generation_kwargs
        )
        if self.export_reasoning:
            self._last_reasoning = [extract_reasoning(r) for r in raw]
        else:
            self._last_reasoning = []
        return [extract_prompt(r) for r in raw]


class _ThinkingTokenBudgetProcessor:
    """Logits processor that caps the number of tokens inside <think> blocks.

    When the budget is nearly exhausted (last 5%), softly nudges towards
    ending the think block.  When exhausted, forces </think> emission.
    """

    def __init__(self, tokenizer, max_thinking_tokens: int = 1024):
        self.max_thinking_tokens = max_thinking_tokens
        self.think_end_token = tokenizer.encode("</think>", add_special_tokens=False)[0]
        self.nl_token = tokenizer.encode("\n", add_special_tokens=False)[0]
        self.tokens_generated = 0
        self.stopped_thinking = False
        self._neg_inf = float("-inf")

    def __call__(self, input_ids, scores):
        if self.stopped_thinking:
            return scores

        self.tokens_generated += 1

        # Check if </think> was already emitted
        if input_ids.shape[-1] > 0 and input_ids[0, -1].item() == self.think_end_token:
            self.stopped_thinking = True
            return scores

        # Hard stop: force newline then </think>
        if self.tokens_generated >= self.max_thinking_tokens:
            scores[:, :] = self._neg_inf
            scores[:, self.think_end_token] = 0.0
            return scores

        # Soft nudge: last 5% of budget, boost </think> and \n
        if self.tokens_generated >= self.max_thinking_tokens * 0.95:
            scores[:, self.think_end_token] += 5.0
            scores[:, self.nl_token] += 2.0

        return scores


class Qwen3VLThinkingCaptioner(BaseVLMCaptioner):
    """Qwen3-VL-8B-Thinking model with internal chain-of-thought reasoning."""

    uses_device_map_auto = True

    def __init__(
        self,
        device: str = "cuda",
        template_mode: str = "structured",
        max_thinking_tokens: int = 1024,
        export_reasoning: bool = False,
        **kwargs,
    ):
        self.max_thinking_tokens = max_thinking_tokens
        super().__init__(device=device, template_mode=template_mode, export_reasoning=export_reasoning, **kwargs)

    @property
    def model_name(self) -> str:
        return "qwen-3-vl-thinking"

    def _initialize_model(self):
        """Initialize Qwen3-VL-8B-Thinking model."""
        model_id = "Qwen/Qwen3-VL-8B-Thinking"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )

    @staticmethod
    def _strip_think_blocks(text: str) -> str:
        """Remove <think>...</think> blocks from model output.

        Handles both complete blocks and truncated output where
        </think> was never emitted (e.g. when max_new_tokens is
        exhausted before the budget processor can force closure).
        """
        import re

        # First try: complete <think>...</think> blocks
        stripped = re.sub(r"<think>[\s\S]*?</think>", "", text)
        # Fallback: unclosed <think> block (truncated output)
        stripped = re.sub(r"<think>[\s\S]*$", "", stripped)
        return stripped.strip()

    @torch.no_grad()
    def _generate_raw(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        **kwargs,
    ) -> List[str]:
        """Generate raw VLM output with thinking, then strip think blocks."""
        messages = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": self._get_system_prompt()},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": task_prompt},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        # Build logits processor for thinking budget
        budget_processor = _ThinkingTokenBudgetProcessor(
            self.processor.tokenizer, self.max_thinking_tokens
        )

        # Thinking model needs more tokens: budget + answer tokens
        base_max_tokens = kwargs.get("max_new_tokens", 128)
        total_max_tokens = self.max_thinking_tokens + base_max_tokens

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=total_max_tokens,
            top_p=kwargs.get("top_p", 0.8),
            top_k=kwargs.get("top_k", 20),
            temperature=temperature,
            num_return_sequences=num_variants,
            logits_processor=[budget_processor],
        )
        input_len = inputs.input_ids.shape[1]
        generated_ids_trimmed = [out_ids[input_len:] for out_ids in generated_ids]
        self._record_generation(generated_ids_trimmed)
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        # Strip <think>...</think> blocks before returning
        return [self._strip_think_blocks(t) for t in output_text]

    @torch.no_grad()
    def generate_prompts(
        self,
        image: Image.Image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
        **generation_kwargs,
    ) -> List[str]:
        """Generate diffusion prompts for an image."""
        raw = self._generate_raw(
            image, task_prompt, num_variants, temperature, **generation_kwargs
        )
        return [extract_prompt(r) for r in raw]


class Gemma3VLCaptioner(BaseVLMCaptioner):
    """Gemma 3 12B-IT multimodal captioner (Google, March 2025).

    Used for the cross-VLM-family rebuttal experiment.
    """

    uses_device_map_auto = True

    @property
    def model_name(self) -> str:
        return "gemma-3-12b"

    def _initialize_model(self):
        """Initialize Gemma 3 12B-IT model."""
        if Gemma3ForConditionalGeneration is None:
            raise ImportError(
                "Gemma3ForConditionalGeneration is not available. "
                "Upgrade transformers (>=4.50) to use gemma-3-12b."
            )
        model_id = "google/gemma-3-12b-it"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        )

    @torch.no_grad()
    def _generate_raw(
        self,
        image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        **kwargs,
    ) -> List[str]:
        """Generate raw VLM output. Accepts None / single Image / list of Images."""
        if image is None:
            images_list = []
        elif isinstance(image, list):
            images_list = list(image)
        else:
            images_list = [image]

        user_content = [
            {"type": "image", "image": img} for img in images_list
        ]
        user_content.append({"type": "text", "text": task_prompt})

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self._get_system_prompt()}],
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device, dtype=torch.bfloat16)

        input_len = inputs.input_ids.shape[1]

        output_text = []
        for _ in range(num_variants):
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=kwargs.get("max_new_tokens", 128),
                top_p=kwargs.get("top_p", 0.95),
                top_k=kwargs.get("top_k", 64),
                temperature=temperature,
                do_sample=temperature > 0,
            )
            trimmed = generated_ids[0][input_len:]
            self._record_generation([trimmed])
            decoded = self.processor.decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            output_text.append(decoded)
        return output_text

    @torch.no_grad()
    def generate_prompts(
        self,
        image,
        task_prompt: str,
        num_variants: int = 1,
        temperature: float = 0.7,
        max_length: int = 1000,
        **generation_kwargs,
    ) -> List[str]:
        """Generate diffusion prompts for an image (or list / None)."""
        raw = self._generate_raw(
            image, task_prompt, num_variants, temperature, **generation_kwargs
        )
        if self.export_reasoning:
            self._last_reasoning = [extract_reasoning(r) for r in raw]
        else:
            self._last_reasoning = []
        return [extract_prompt(r) for r in raw]


def get_vlm_captioner(
    model_name: str,
    device: str = "cuda",
    template_mode: str = "structured",
    **kwargs,
) -> BaseVLMCaptioner:
    """Factory function to create a VLM captioner instance.

    Args:
        model_name: Name of the model
        device: Device to run the model on ("cuda" or "cpu")
        template_mode: Template set — "structured" or "minimal"
        **kwargs: Additional keyword arguments passed to the captioner constructor

    Returns:
        Instance of the requested VLM captioner

    Raises:
        ValueError: If model_name is not recognized
    """
    # Active models
    models = {
        "blip2": BLIP2Captioner,
        "qwen-vl-chat": QwenVLChatCaptioner,
        "qwen-2.5-vl": Qwen25VLInstructCaptioner,
        "qwen-3-vl": Qwen3VLCaptioner,
        "qwen-3-vl-thinking": Qwen3VLThinkingCaptioner,
        "gemma-3-12b": Gemma3VLCaptioner,
    }

    model_class = models.get(model_name)

    # Deprecated models (lazy import to keep vlm.py lean)
    if model_class is None:
        _deprecated_keys = {"blip1-ic", "qwen-2-vl", "qwen-2.5-vl-captioner", "idefics2"}
        if model_name in _deprecated_keys:
            from .vlm_deprecated import (
                BLIP1ICCaptioner as _BLIP1IC,
                Idefics2Captioner as _Idefics2,
                Qwen25VLCaptioner as _Qwen25VLCaptioner,
                Qwen2VLCaptioner as _Qwen2VL,
            )
            import warnings
            _dep_map = {
                "blip1-ic": _BLIP1IC,
                "qwen-2-vl": _Qwen2VL,
                "qwen-2.5-vl-captioner": _Qwen25VLCaptioner,
                "idefics2": _Idefics2,
            }
            model_class = _dep_map[model_name]
            warnings.warn(
                f"VLM model '{model_name}' is deprecated. See vlm_deprecated.py.",
                DeprecationWarning,
                stacklevel=2,
            )

    if model_class is None:
        all_keys = list(models.keys()) + ["blip1-ic", "qwen-2-vl", "qwen-2.5-vl-captioner", "idefics2"]
        raise ValueError(
            f"Unknown VLM model: {model_name}. "
            f"Available models: {', '.join(all_keys)}"
        )

    return model_class(device=device, template_mode=template_mode, **kwargs)


# Backward compatibility alias
class VLMCaptioner:
    """Backward compatibility wrapper for the old API."""

    def __new__(cls, model_name: str = "blip2", device: str = "cuda", **kwargs):
        return get_vlm_captioner(model_name, device, **kwargs)


# Backward-compat re-exports of deprecated classes (lazy, triggers DeprecationWarning)
def __getattr__(name):
    _deprecated_classes = {
        "BLIP1ICCaptioner", "Qwen2VLCaptioner",
        "Qwen25VLCaptioner", "Idefics2Captioner",
    }
    if name in _deprecated_classes:
        import warnings
        from . import vlm_deprecated
        warnings.warn(
            f"{name} is deprecated. Import from models.vlm_deprecated instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(vlm_deprecated, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
