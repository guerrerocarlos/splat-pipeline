"""Frame selection and quality filtering."""
from __future__ import annotations
import logging
import shutil
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def compute_sharpness(image_path: Path) -> float:
    """Return Laplacian variance as a sharpness measure (higher = sharper)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def compute_histogram_similarity(img1_path: Path, img2_path: Path) -> float:
    """Return normalised histogram correlation in [0, 1] between two images."""
    def _hist(path: Path) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"Cannot read image: {path}")
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(h, h, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return h

    h1 = _hist(img1_path)
    h2 = _hist(img2_path)
    score = cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL)
    return float(max(0.0, min(1.0, score)))


def is_dark_frame(image_path: Path, threshold: float = 10.0) -> bool:
    """Return True if the mean brightness of the image is below *threshold*."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")
    return float(img.mean()) < threshold


def select_frames(
    frame_paths: List[Path],
    min_sharpness: float = 100.0,
    duplicate_threshold: float = 0.95,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    """Filter frames by quality and copy selected ones to *output_dir*.

    Filtering stages (in order):
    1. Dark frame removal.
    2. Blur / sharpness removal.
    3. Near-duplicate removal (histogram similarity).

    Parameters
    ----------
    frame_paths:
        Ordered list of frame paths to evaluate.
    min_sharpness:
        Minimum Laplacian variance; frames below this are rejected.
    duplicate_threshold:
        Histogram correlation above this threshold marks a frame as duplicate.
    output_dir:
        If provided, selected frames are copied here.

    Returns
    -------
    List[Path]
        Paths of selected frames (original paths or copies in output_dir).
    """
    if not frame_paths:
        logger.warning("No frames provided to select_frames.")
        return []

    total = len(frame_paths)
    dark_rejected = 0
    blur_rejected = 0
    dup_rejected = 0
    kept: List[Path] = []
    last_kept: Optional[Path] = None

    for path in frame_paths:
        # 1. Dark frame check
        try:
            if is_dark_frame(path):
                logger.debug("Dark frame rejected: %s", path.name)
                dark_rejected += 1
                continue
        except ValueError as exc:
            logger.warning("Skipping unreadable frame %s: %s", path.name, exc)
            continue

        # 2. Sharpness check
        try:
            sharpness = compute_sharpness(path)
        except ValueError as exc:
            logger.warning("Skipping unreadable frame %s: %s", path.name, exc)
            continue

        if sharpness < min_sharpness:
            logger.debug(
                "Blurry frame rejected (%.1f < %.1f): %s",
                sharpness, min_sharpness, path.name,
            )
            blur_rejected += 1
            continue

        # 3. Duplicate check
        if last_kept is not None:
            try:
                sim = compute_histogram_similarity(last_kept, path)
                if sim >= duplicate_threshold:
                    logger.debug("Duplicate frame rejected (sim=%.3f): %s", sim, path.name)
                    dup_rejected += 1
                    continue
            except ValueError as exc:
                logger.warning("Histogram error for %s: %s", path.name, exc)

        kept.append(path)
        last_kept = path

    logger.info(
        "Frame selection: %d total → %d kept  "
        "(%d dark, %d blurry, %d duplicate rejected)",
        total, len(kept), dark_rejected, blur_rejected, dup_rejected,
    )

    if output_dir is None:
        return kept

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: List[Path] = []
    for i, src in enumerate(kept):
        dst = output_dir / f"frame_{i:06d}{src.suffix}"
        shutil.copy2(src, dst)
        result.append(dst)

    logger.debug("Copied %d selected frames to %s", len(result), output_dir)
    return result
