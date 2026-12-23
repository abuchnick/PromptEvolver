"""Logging utilities for the pipeline."""

import logging
import sys
from pathlib import Path
from typing import List

from PIL import Image


def setup_logging(log_file: Path) -> logging.Logger:
    """Setup logging to both file and console.

    Args:
        log_file: Path to log file

    Returns:
        Configured logger
    """
    # Create logger
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)

    # Remove existing handlers
    logger.handlers.clear()

    # Create formatters
    detailed_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    simple_formatter = logging.Formatter("%(levelname)s - %(message)s")

    # File handler (detailed)
    file_handler = logging.FileHandler(log_file, mode="a")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(detailed_formatter)
    logger.addHandler(file_handler)

    # Console handler (simpler)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)

    return logger


def log_images_with_captions(
    logger: logging.Logger,
    caption: str,
    images: List[Image.Image],
    similarity_score: float,
):
    """Log caption and associated images.

    Args:
        logger: Logger instance
        caption: Caption text
        images: List of PIL Images
        similarity_score: Similarity score for this caption
    """
    logger.info(f"\n{'-' * 80}")
    logger.info(f"Caption: {caption}")
    logger.info(f"Similarity Score: {similarity_score:.4f}")
    logger.info(f"Number of images: {len(images)}")
    logger.info(f"{'-' * 80}")


def log_batch_progress(
    logger: logging.Logger, current: int, total: int, description: str
):
    """Log progress through a batch.

    Args:
        logger: Logger instance
        current: Current item number
        total: Total number of items
        description: Description of what's being processed
    """
    percentage = (current / total) * 100
    logger.info(f"{description}: {current}/{total} ({percentage:.1f}%)")
