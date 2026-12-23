"""Similarity calculation models (CLIP, BLIP, VLM-based)."""

import logging
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

import open_clip
import torch
from PIL import Image
from transformers import (
    BlipForImageTextRetrieval,
    BlipProcessor,
    CLIPModel,
    CLIPProcessor,
)

logger = logging.getLogger(__name__)


class BaseSimilarityCalculator(ABC):
    """Base class for computing image-text similarity."""

    def __init__(self, device: str = "cuda"):
        """Initialize the similarity calculator.

        Args:
            device: Device to run the model on ("cuda" or "cpu")
        """
        self.device = device
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.torch_dtype = dtype
        self.model = None
        self.processor = None
        self._initialize_model()
        self.model.to(self.device)
        self.model.eval()

    @abstractmethod
    def _initialize_model(self):
        """Initialize the specific similarity model and processor."""
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the name of the model."""
        pass

    @abstractmethod
    def compute_similarity(self, image: Image.Image, text: str) -> float:
        """Compute similarity between image and text.

        Args:
            image: PIL Image
            text: Text string

        Returns:
            Similarity score (0-1 range)
        """
        pass

    @abstractmethod
    def compute_similarity_batch(
        self, images: List[Image.Image], texts: List[str]
    ) -> List[float]:
        """Compute similarity between multiple images and texts in batch.

        Args:
            images: List of PIL Images
            texts: List of text strings (same length as images)

        Returns:
            List of similarity scores (0-1 range)
        """
        pass


class CLIPSimilarityCalculator(BaseSimilarityCalculator):
    """CLIP-based similarity calculator."""

    def __init__(self, device: str = "cuda", use_clip_score: bool = False):
        """Initialize the CLIP similarity calculator.

        Args:
            device: Device to run the model on ("cuda" or "cpu")
            use_clip_score: If True, use CLIP score for similarity.
                         If False, use cosine similarity.
        """
        self.use_clip_score = use_clip_score
        super().__init__(device=device)

    @property
    def model_name(self) -> str:
        return "clip-clip-score" if self.use_clip_score else "clip-cosine"

    def _initialize_model(self):
        """Initialize CLIP model."""
        model_id = "openai/clip-vit-large-patch14"
        self.processor = CLIPProcessor.from_pretrained(model_id, use_fast=True)
        self.model = CLIPModel.from_pretrained(model_id, dtype=self.torch_dtype)

        self.similarity_scale = 1 / self.model.logit_scale.exp().item()
        if self.use_clip_score:
            self.similarity_scale = 1.0

    def compute_similarity(self, image: Image.Image, text: str) -> float:
        """Compute similarity between image and text using CLIP."""
        with torch.no_grad():
            inputs = self.processor(
                text=[text],
                images=image,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)

            outputs = self.model(**inputs)

            # Compute cosine similarity
            logits_per_image = outputs.logits_per_image
            clip_score = logits_per_image.item()
            similarity = clip_score * self.similarity_scale

        return similarity

    def compute_similarity_batch(
        self, images: List[Image.Image], texts: List[str]
    ) -> List[float]:
        """Compute similarity in batch using CLIP."""
        if len(images) != len(texts):
            raise ValueError("Number of images must match number of texts")

        with torch.no_grad():
            # CLIP supports true batching
            inputs = self.processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=77,
            ).to(self.device)

            outputs = self.model(**inputs)

            # Compute cosine similarity for each pair
            logits_per_image = outputs.logits_per_image
            # Get diagonal elements (each image with its text)
            clip_scores = [logits_per_image[i, i].item() for i in range(len(images))]
            similarities = [
                clip_score * self.similarity_scale for clip_score in clip_scores
            ]

        return similarities

    def compute_image_similarity(
        self, image1: Image.Image, image2: Image.Image
    ) -> float:
        """Compute similarity between two images using CLIP embeddings.

        Args:
            image1: First PIL Image
            image2: Second PIL Image

        Returns:
            Cosine similarity score between image embeddings
        """
        with torch.no_grad():
            # Process both images
            inputs1 = self.processor(images=image1, return_tensors="pt").to(self.device)
            inputs2 = self.processor(images=image2, return_tensors="pt").to(self.device)

            # Get image embeddings (newer transformers returns BaseModelOutputWithPooling)
            emb1 = self.model.get_image_features(**inputs1)
            emb2 = self.model.get_image_features(**inputs2)
            if hasattr(emb1, "pooler_output"):
                emb1 = emb1.pooler_output
            if hasattr(emb2, "pooler_output"):
                emb2 = emb2.pooler_output

            # Normalize embeddings
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            # Cosine similarity
            similarity = (emb1 @ emb2.T).item()

        return similarity

    def compute_image_similarity_batch(
        self, images1: List[Image.Image], images2: List[Image.Image]
    ) -> List[float]:
        """Compute similarity between pairs of images in batch.

        Args:
            images1: List of first images
            images2: List of second images (must match length of images1)

        Returns:
            List of cosine similarity scores
        """
        if len(images1) != len(images2):
            raise ValueError("Number of images in both lists must match")

        with torch.no_grad():
            inputs1 = self.processor(images=images1, return_tensors="pt").to(
                self.device
            )
            inputs2 = self.processor(images=images2, return_tensors="pt").to(
                self.device
            )

            emb1 = self.model.get_image_features(**inputs1)
            emb2 = self.model.get_image_features(**inputs2)
            if hasattr(emb1, "pooler_output"):
                emb1 = emb1.pooler_output
            if hasattr(emb2, "pooler_output"):
                emb2 = emb2.pooler_output

            # Normalize
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            # Diagonal cosine similarities (each image1[i] with image2[i])
            similarities = (emb1 * emb2).sum(dim=-1).tolist()

        return similarities


class OpenCLIPSimilarityCalculator(BaseSimilarityCalculator):
    """OpenCLIP-based similarity calculator using open_clip package."""

    def __init__(
        self,
        device: str = "cuda",
        model_name: str = "ViT-g-14",  # TODO could also be "ViT-SO400M-14-SigLIP-384"
        pretrained: str = "laion2b_s12b_b42k",  # TODO could also be "webli"
    ):
        """Initialize the OpenCLIP similarity calculator.

        Args:
            device: Device to run the model on ("cuda" or "cpu")
            model_name: OpenCLIP model architecture (default: "ViT-g-14")
            pretrained: Pretrained weights to use (default: "laion2b_s12b_b42k")
        """
        self._model_name = model_name
        self._pretrained = pretrained
        super().__init__(device=device)

    @property
    def model_name(self) -> str:
        return f"openclip-{self._model_name}-{self._pretrained}"

    def _initialize_model(self):
        """Initialize OpenCLIP model."""
        model, _, preprocess = open_clip.create_model_and_transforms(
            self._model_name, pretrained=self._pretrained
        )
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(self._model_name)

        # Set model to eval mode and appropriate dtype
        if self.device == "cuda":
            self.model = self.model.to(self.device, dtype=self.torch_dtype)

        # Get the logit scale for normalization
        self.logit_scale = self.model.logit_scale.exp().item()

    def compute_similarity(self, image: Image.Image, text: str) -> float:
        """Compute similarity between image and text using OpenCLIP."""
        with torch.no_grad():
            # Preprocess image
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)

            # Tokenize text
            text_input = self.tokenizer([text]).to(self.device)

            # Get features
            image_features = self.model.encode_image(image_input)
            text_features = self.model.encode_text(text_input)

            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Compute similarity (cosine similarity normalized)
            similarity = (image_features @ text_features.T).item()

        return similarity

    def compute_similarity_batch(
        self, images: List[Image.Image], texts: List[str]
    ) -> List[float]:
        """Compute similarity in batch using OpenCLIP."""
        if len(images) != len(texts):
            raise ValueError("Number of images must match number of texts")

        with torch.no_grad():
            # Preprocess images
            image_inputs = torch.stack([self.preprocess(img) for img in images]).to(
                self.device
            )

            # Tokenize texts
            text_inputs = self.tokenizer(texts).to(self.device)

            # Get features
            image_features = self.model.encode_image(image_inputs)
            text_features = self.model.encode_text(text_inputs)

            # Normalize features
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Compute diagonal similarities
            # (each image with its corresponding text)
            similarities = (image_features * text_features).sum(dim=-1).tolist()

        return similarities

    def compute_image_similarity(
        self, image1: Image.Image, image2: Image.Image
    ) -> float:
        """Compute similarity between two images using OpenCLIP embeddings.

        Args:
            image1: First PIL Image
            image2: Second PIL Image

        Returns:
            Cosine similarity score between image embeddings
        """
        with torch.no_grad():
            # Preprocess both images
            image_input1 = (
                self.preprocess(image1)
                .unsqueeze(0)
                .to(self.device, dtype=self.torch_dtype)
            )
            image_input2 = (
                self.preprocess(image2)
                .unsqueeze(0)
                .to(self.device, dtype=self.torch_dtype)
            )

            # Get image features
            emb1 = self.model.encode_image(image_input1)
            emb2 = self.model.encode_image(image_input2)

            # Normalize embeddings
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            # Cosine similarity
            similarity = (emb1 @ emb2.T).item()

        return similarity

    def compute_image_similarity_batch(
        self, images1: List[Image.Image], images2: List[Image.Image]
    ) -> List[float]:
        """Compute similarity between pairs of images in batch.

        Args:
            images1: List of first images
            images2: List of second images (must match length of images1)

        Returns:
            List of cosine similarity scores
        """
        if len(images1) != len(images2):
            raise ValueError("Number of images in both lists must match")

        with torch.no_grad():
            # Preprocess images
            image_inputs1 = torch.stack([self.preprocess(img) for img in images1]).to(
                self.device, dtype=self.torch_dtype
            )
            image_inputs2 = torch.stack([self.preprocess(img) for img in images2]).to(
                self.device, dtype=self.torch_dtype
            )

            # Get image features
            emb1 = self.model.encode_image(image_inputs1)
            emb2 = self.model.encode_image(image_inputs2)

            # Normalize
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            # Diagonal cosine similarities (each image1[i] with image2[i])
            similarities = (emb1 * emb2).sum(dim=-1).tolist()

        return similarities


class BLIPSimilarityCalculator(BaseSimilarityCalculator):
    """BLIP-based similarity calculator."""

    def __init__(self, device: str = "cuda", use_itm_head: bool = False):
        """Initialize the BLIP similarity calculator.

        Args:
            device: Device to run the model on ("cuda" or "cpu")
            use_itm_head: If True, use ITM head for matching probability.
                         If False, use cosine similarity.
        """
        self.use_itm_head = use_itm_head
        super().__init__(device=device)

    @property
    def model_name(self) -> str:
        return "blip-itm" if self.use_itm_head else "blip-cosine"

    def _initialize_model(self):
        """Initialize BLIP model for image-text retrieval."""
        model_id = "Salesforce/blip-itm-base-coco"
        self.processor = BlipProcessor.from_pretrained(model_id, use_fast=True)
        dtype = self.torch_dtype
        self.model = BlipForImageTextRetrieval.from_pretrained(model_id, dtype=dtype)

    def compute_similarity(self, image: Image.Image, text: str) -> float:
        """Compute similarity between image and text using BLIP."""
        with torch.no_grad():
            inputs = self.processor(images=image, text=text, return_tensors="pt").to(
                self.device, self.torch_dtype
            )

            scores = self.model(**inputs, use_itm_head=self.use_itm_head)[0]

            if self.use_itm_head:
                # ITM score (matching probability)
                itm_scores = torch.nn.functional.softmax(scores, dim=-1)
                similarity = itm_scores[0, 1].item()
            else:
                # Cosine similarity
                similarity = scores[0, 0].item()

        return similarity

    def compute_similarity_batch(
        self, images: List[Image.Image], texts: List[str]
    ) -> List[float]:
        """Compute similarity in batch using BLIP."""
        if len(images) != len(texts):
            raise ValueError("Number of images must match number of texts")

        with torch.no_grad():
            inputs = self.processor(images=images, text=texts, return_tensors="pt").to(
                self.device, self.torch_dtype
            )

            scores = self.model(**inputs, use_itm_head=self.use_itm_head)[0]

            if self.use_itm_head:
                # ITM score (matching probability)
                itm_scores = torch.nn.functional.softmax(scores, dim=-1)
                similarities = itm_scores[:, 1].tolist()
            else:
                # Cosine similarity
                similarities = [scores[i, i].item() for i in range(len(images))]

        return similarities

    def compute_image_similarity(
        self, image1: Image.Image, image2: Image.Image
    ) -> float:
        """Compute similarity between two images using BLIP embeddings.

        Note: BLIP is primarily designed for image-text matching.
        For image-to-image similarity, this uses the vision encoder embeddings.

        Args:
            image1: First PIL Image
            image2: Second PIL Image

        Returns:
            Cosine similarity score between image embeddings
        """
        with torch.no_grad():
            # Process both images
            inputs1 = self.processor(images=image1, return_tensors="pt").to(
                self.device, self.torch_dtype
            )
            inputs2 = self.processor(images=image2, return_tensors="pt").to(
                self.device, self.torch_dtype
            )

            # Get image embeddings from vision encoder
            emb1 = self.model.vision_model(**inputs1)[1]  # pooled output
            emb2 = self.model.vision_model(**inputs2)[1]

            # Normalize embeddings
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            # Cosine similarity
            similarity = (emb1 @ emb2.T).item()

        return similarity

    def compute_image_similarity_batch(
        self, images1: List[Image.Image], images2: List[Image.Image]
    ) -> List[float]:
        """Compute similarity between pairs of images in batch.

        Args:
            images1: List of first images
            images2: List of second images (must match length of images1)

        Returns:
            List of cosine similarity scores
        """
        if len(images1) != len(images2):
            raise ValueError("Number of images in both lists must match")

        with torch.no_grad():
            inputs1 = self.processor(images=images1, return_tensors="pt").to(
                self.device, self.torch_dtype
            )
            inputs2 = self.processor(images=images2, return_tensors="pt").to(
                self.device, self.torch_dtype
            )

            # Get image embeddings
            emb1 = self.model.vision_model(**inputs1)[1]
            emb2 = self.model.vision_model(**inputs2)[1]

            # Normalize
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb2 = emb2 / emb2.norm(dim=-1, keepdim=True)

            # Diagonal cosine similarities
            similarities = (emb1 * emb2).sum(dim=-1).tolist()

        return similarities


class DreamSimSimilarityCalculator(BaseSimilarityCalculator):
    """DreamSim perceptual similarity calculator (image-image only).

    Uses concatenated CLIP+OpenCLIP+DINO embeddings trained on human judgments.
    Only supports image-to-image similarity (for evolutionary pipeline).
    """

    def _initialize_model(self):
        """Initialize DreamSim model."""
        import sys

        try:
            from dreamsim import dreamsim
        except ImportError:
            raise ImportError(
                "dreamsim is not installed. Install with: pip install dreamsim"
            )

        # DreamSim uses torch.hub.load('facebookresearch/dino') which does
        # `from utils import trunc_normal_` expecting DINO's own utils.py.
        # Our project's src/utils/ collides. We must temporarily:
        #   1. Remove src/ from sys.path
        #   2. Remove cached 'utils' from sys.modules (already imported by run_dataset.py)
        src_dir = str(Path(__file__).resolve().parent.parent)
        removed_paths = [p for p in sys.path if p == src_dir]
        for p in removed_paths:
            sys.path.remove(p)
        saved_modules = {}
        for key in list(sys.modules):
            if key == "utils" or key.startswith("utils."):
                saved_modules[key] = sys.modules.pop(key)
        try:
            cache_dir = os.environ.get(
                "DREAMSIM_CACHE_DIR",
                os.path.join(os.path.expanduser("~"), ".cache", "dreamsim"),
            )
            self.model, self.preprocess_fn = dreamsim(
                pretrained=True,
                device=self.device,
                cache_dir=cache_dir,
            )
        finally:
            sys.path.extend(removed_paths)
            sys.modules.update(saved_modules)

    @property
    def model_name(self) -> str:
        return "dreamsim"

    def compute_similarity(self, image: Image.Image, text: str) -> float:
        """Not supported - DreamSim is image-image only."""
        raise NotImplementedError(
            "DreamSim is an image-to-image perceptual similarity metric and does not "
            "support image-text comparison. Use this metric only in the evolutionary "
            "pipeline (--evolution-mode ga/de) with image-to-image fitness evaluation. "
            "For baseline pipeline, use clip-cosine, openclip, or blip-cosine."
        )

    def compute_similarity_batch(
        self, images: List[Image.Image], texts: List[str]
    ) -> List[float]:
        """Not supported - DreamSim is image-image only."""
        raise NotImplementedError(
            "DreamSim does not support image-text similarity. "
            "Use in evolutionary pipeline only."
        )

    def compute_image_similarity(
        self, image1: Image.Image, image2: Image.Image
    ) -> float:
        """Compute perceptual similarity between two images using DreamSim.

        Returns similarity score in [0, 1] where 1.0 is identical.
        DreamSim outputs distance (lower=more similar), converted to similarity.
        """
        # Preprocess images (preprocess_fn already returns [1, C, H, W])
        img1_tensor = self.preprocess_fn(image1).to(self.device)
        img2_tensor = self.preprocess_fn(image2).to(self.device)
        if img1_tensor.dim() == 3:
            img1_tensor = img1_tensor.unsqueeze(0)
        if img2_tensor.dim() == 3:
            img2_tensor = img2_tensor.unsqueeze(0)

        with torch.no_grad():
            # DreamSim returns distance (unbounded)
            distance = self.model(img1_tensor, img2_tensor)

        # Convert distance to similarity: 1/(1+d)
        # distance=0 → similarity=1.0 (perfect match)
        # distance=1 → similarity=0.5
        # distance→∞ → similarity→0
        similarity = 1.0 / (1.0 + distance.item())

        return similarity

    def compute_image_similarity_batch(
        self, images1: List[Image.Image], images2: List[Image.Image]
    ) -> List[float]:
        """Compute perceptual similarity for batches of image pairs."""
        if len(images1) != len(images2):
            raise ValueError(
                f"Number of images must match: {len(images1)} vs {len(images2)}"
            )

        # DreamSim doesn't have native batching, iterate pairs
        # TODO validate this
        similarities = []
        for img1, img2 in zip(images1, images2):
            sim = self.compute_image_similarity(img1, img2)
            similarities.append(sim)

        return similarities


VLM_COMPARISON_PROMPT = """\
You are an image similarity evaluator. Compare Image 1 (original) and Image 2 (generated reconstruction).

Analyze the following aspects, then provide a single similarity score.

## Low-Level Analysis
- Color palette, tones, distribution
- Textures, patterns, surface details
- Shapes, edges, spatial layout
- Lighting, shadows, contrast

## High-Level Analysis
- Main subjects, objects, arrangement
- Scene type, setting, background
- Style, artistic quality
- Mood, atmosphere

## Scoring Guidelines
- 0.0: Completely unrelated images
- 0.3: Some shared elements but major differences
- 0.5: Same general content, notable differences in details
- 0.7: Very similar, minor detail differences
- 1.0: Nearly identical

After your analysis, output your final score on its own line in exactly this format:
SIMILARITY_SCORE: <score>
"""


class VLMSimilarityCalculator:
    """VLM-based image similarity scorer (image-image only, post-hoc).

    Uses a pre-loaded VLM captioner (e.g. Qwen-3-VL) to compare two images
    via structured chain-of-thought reasoning and produce a similarity score
    in [0, 1]. This class does NOT inherit from BaseSimilarityCalculator since
    it doesn't follow the standard model/processor pattern — it wraps an
    existing VLM captioner reference.
    """

    def __init__(self, vlm_captioner):
        """Accept a pre-loaded VLM captioner (Qwen-3-VL).

        Args:
            vlm_captioner: An initialized BaseVLMCaptioner instance whose
                .model and .processor attributes will be used directly.
        """
        self.vlm = vlm_captioner

    @property
    def model_name(self) -> str:
        return "vlm-score"

    def compute_image_similarity(
        self, original: Image.Image, generated: Image.Image
    ) -> float:
        """Compare two images using VLM with structured reasoning.

        Args:
            original: The original/target image.
            generated: The generated reconstruction image.

        Returns:
            Similarity score in [0, 1].
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": original},
                    {"type": "image", "image": generated},
                    {"type": "text", "text": VLM_COMPARISON_PROMPT},
                ],
            },
        ]

        inputs = self.vlm.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.vlm.device)

        with torch.no_grad():
            generated_ids = self.vlm.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.1,
                top_p=0.9,
                top_k=10,
                do_sample=True,
            )

        input_len = inputs.input_ids.shape[1]
        output_ids = generated_ids[0][input_len:]
        output_text = self.vlm.processor.decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        score = self._parse_score(output_text)
        logger.info("VLM similarity score: %.3f", score)
        logger.debug("VLM reasoning output:\n%s", output_text)
        return score

    def compute_image_similarity_batch(
        self, originals: List[Image.Image], generateds: List[Image.Image]
    ) -> List[float]:
        """Compute VLM similarity for multiple image pairs.

        No native batching for multi-image VLM comparison — iterates pairs.

        Args:
            originals: List of original images.
            generateds: List of generated images (same length).

        Returns:
            List of similarity scores in [0, 1].
        """
        if len(originals) != len(generateds):
            raise ValueError(
                f"Number of images must match: {len(originals)} vs {len(generateds)}"
            )
        return [
            self.compute_image_similarity(orig, gen)
            for orig, gen in zip(originals, generateds)
        ]

    @staticmethod
    def _parse_score(text: str) -> float:
        """Parse similarity score from VLM output.

        Primary: regex for SIMILARITY_SCORE: <float>
        Fallback: scan last 5 lines for any float.
        On failure: return 0.5.
        """
        # Primary pattern
        match = re.search(r"SIMILARITY_SCORE:\s*([\d.]+)", text)
        if match:
            try:
                return max(0.0, min(1.0, float(match.group(1))))
            except ValueError:
                pass

        # Fallback: look for a float in the last 5 lines
        lines = text.strip().splitlines()
        for line in reversed(lines[-5:]):
            float_match = re.search(r"\b(0\.\d+|1\.0|0|1)\b", line)
            if float_match:
                try:
                    return max(0.0, min(1.0, float(float_match.group(1))))
                except ValueError:
                    pass

        logger.warning(
            "Could not parse VLM similarity score from output, returning 0.5"
        )
        return 0.5


def get_similarity_calculator(
    model_name: str, device: str = "cuda"
) -> BaseSimilarityCalculator:
    """Factory function to create a similarity calculator instance.

    Args:
        model_name: Name of the model
            ("clip-cosine", "clip-clip-score", "openclip", "openclip-siglip",
             "blip-cosine", "blip-itm", or "dreamsim")
        device: Device to run the model on ("cuda" or "cpu")

    Returns:
        Instance of the requested similarity calculator

    Raises:
        ValueError: If model_name is not recognized
    """
    if model_name == "clip-cosine":
        return CLIPSimilarityCalculator(device=device, use_clip_score=False)
    elif model_name == "clip-clip-score":
        return CLIPSimilarityCalculator(device=device, use_clip_score=True)
    elif model_name == "openclip":
        return OpenCLIPSimilarityCalculator(
            device=device, model_name="ViT-g-14", pretrained="laion2b_s12b_b42k"
        )
    elif model_name == "openclip-siglip":
        return OpenCLIPSimilarityCalculator(
            device=device, model_name="ViT-SO400M-14-SigLIP-384", pretrained="webli"
        )
    elif model_name == "blip-cosine":
        return BLIPSimilarityCalculator(device=device, use_itm_head=False)
    elif model_name == "blip-itm":
        return BLIPSimilarityCalculator(device=device, use_itm_head=True)
    elif model_name == "dreamsim":
        return DreamSimSimilarityCalculator(device=device)
    elif model_name == "vlm-score":
        raise ValueError(
            "'vlm-score' requires a VLM captioner and can only be used via "
            "--auxiliary-similarity-models, not as --similarity-model."
        )
    else:
        available = [
            "clip-cosine",
            "clip-clip-score",
            "openclip",
            "openclip-siglip",
            "blip-cosine",
            "blip-itm",
            "dreamsim",
        ]
        raise ValueError(
            f"Unknown similarity model: {model_name}. Available: {', '.join(available)}"
        )


# Backward compatibility alias
class SimilarityCalculator:
    """Backward compatibility wrapper for the old API."""

    def __new__(cls, model_name: str = "clip-cosine", device: str = "cuda"):
        return get_similarity_calculator(model_name, device)
