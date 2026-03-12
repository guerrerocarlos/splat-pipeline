"""COLMAP wrapper for feature extraction, matching and reconstruction."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import List

from .utils import run_command

logger = logging.getLogger(__name__)


class ColmapError(RuntimeError):
    """Raised when a COLMAP command fails."""


class ColmapRunner:
    """Thin wrapper around the COLMAP CLI.

    Parameters
    ----------
    workspace_dir:
        Root COLMAP workspace directory (will be created if absent).
    image_dir:
        Directory containing the input images.
    use_gpu:
        Enable GPU acceleration (requires a CUDA-capable GPU and COLMAP GPU build).
    """

    def __init__(self, workspace_dir: Path, image_dir: Path, use_gpu: bool = False) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.image_dir = Path(image_dir)
        self.use_gpu = use_gpu
        self.database_path = self.workspace_dir / "database.db"
        self.sparse_dir = self.workspace_dir / "sparse"
        self.dense_dir = self.workspace_dir / "dense"

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.sparse_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _gpu_flag(self) -> str:
        return "1" if self.use_gpu else "0"

    def _run(self, cmd: List[str]) -> None:
        try:
            run_command(cmd, cwd=self.workspace_dir)
        except RuntimeError as exc:
            raise ColmapError(str(exc)) from exc

    # ------------------------------------------------------------------
    # Public pipeline steps
    # ------------------------------------------------------------------

    def extract_features(self) -> None:
        """Run COLMAP feature extractor (SIFT)."""
        logger.info("COLMAP: extracting features …")
        cmd = [
            "colmap", "feature_extractor",
            "--database_path", str(self.database_path),
            "--image_path", str(self.image_dir),
            "--ImageReader.single_camera", "1",
            "--SiftExtraction.use_gpu", self._gpu_flag(),
        ]
        self._run(cmd)
        logger.info("COLMAP: feature extraction complete.")

    def match_features(self, mode: str = "sequential") -> None:
        """Run feature matching.

        Parameters
        ----------
        mode:
            ``"sequential"`` (fast, good for video) or ``"exhaustive"`` (thorough).
        """
        if mode == "sequential":
            matcher = "sequential_matcher"
        elif mode == "exhaustive":
            matcher = "exhaustive_matcher"
        else:
            raise ColmapError(
                f"Unknown matching mode: {mode!r}. Use 'sequential' or 'exhaustive'."
            )

        logger.info("COLMAP: matching features (%s) …", mode)
        cmd = [
            "colmap", matcher,
            "--database_path", str(self.database_path),
            "--SiftMatching.use_gpu", self._gpu_flag(),
        ]
        self._run(cmd)
        logger.info("COLMAP: feature matching complete.")

    def sparse_reconstruct(self) -> None:
        """Run COLMAP mapper (sparse SfM reconstruction)."""
        logger.info("COLMAP: running sparse reconstruction (mapper) …")
        cmd = [
            "colmap", "mapper",
            "--database_path", str(self.database_path),
            "--image_path", str(self.image_dir),
            "--output_path", str(self.sparse_dir),
        ]
        self._run(cmd)
        logger.info("COLMAP: sparse reconstruction complete.")

    def undistort_images(self) -> None:
        """Undistort images for dense reconstruction."""
        logger.info("COLMAP: undistorting images …")
        self.dense_dir.mkdir(parents=True, exist_ok=True)
        # COLMAP mapper writes sub-directories 0, 1, … Pick the first one.
        sparse_models = sorted(self.sparse_dir.iterdir())
        if not sparse_models:
            raise ColmapError("No sparse model found in %s" % self.sparse_dir)
        sparse_model_path = sparse_models[0]

        cmd = [
            "colmap", "image_undistorter",
            "--image_path", str(self.image_dir),
            "--input_path", str(sparse_model_path),
            "--output_path", str(self.dense_dir),
            "--output_type", "COLMAP",
        ]
        self._run(cmd)
        logger.info("COLMAP: image undistortion complete.")

    def dense_reconstruct(self) -> None:
        """Run dense reconstruction (patch match stereo + stereo fusion)."""
        logger.info("COLMAP: running patch match stereo …")
        cmd_stereo = [
            "colmap", "patch_match_stereo",
            "--workspace_path", str(self.dense_dir),
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "true",
        ]
        self._run(cmd_stereo)

        logger.info("COLMAP: running stereo fusion …")
        fused_ply = self.dense_dir / "fused.ply"
        cmd_fuse = [
            "colmap", "stereo_fusion",
            "--workspace_path", str(self.dense_dir),
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_path", str(fused_ply),
        ]
        self._run(cmd_fuse)
        logger.info("COLMAP: dense reconstruction complete. Output: %s", fused_ply)
