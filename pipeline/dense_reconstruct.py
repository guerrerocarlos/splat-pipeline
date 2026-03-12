"""Helpers for locating and loading COLMAP reconstruction outputs."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import open3d as o3d

logger = logging.getLogger(__name__)


def get_sparse_pointcloud_path(colmap_workspace: Path) -> Optional[Path]:
    """Return the path to COLMAP sparse points3D file, or None if not found.

    COLMAP mapper writes models under ``<workspace>/sparse/0/``, ``sparse/1/``, etc.
    This function returns the points3D.bin (or .txt) from the best (first) model.
    """
    sparse_dir = Path(colmap_workspace) / "sparse"
    if not sparse_dir.exists():
        logger.debug("Sparse dir not found: %s", sparse_dir)
        return None

    for model_dir in sorted(sparse_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for name in ("points3D.bin", "points3D.txt"):
            candidate = model_dir / name
            if candidate.exists():
                logger.debug("Found sparse point cloud: %s", candidate)
                return candidate

    logger.debug("No sparse points3D file found under %s", sparse_dir)
    return None


def get_dense_pointcloud_path(colmap_workspace: Path) -> Optional[Path]:
    """Return the path to the dense fused.ply, or None if not found."""
    fused = Path(colmap_workspace) / "dense" / "fused.ply"
    if fused.exists():
        logger.debug("Found dense point cloud: %s", fused)
        return fused
    logger.debug("Dense fused.ply not found at %s", fused)
    return None


def colmap_to_open3d(ply_path: Path) -> o3d.geometry.PointCloud:
    """Load a PLY file (e.g. COLMAP fused.ply) into an Open3D PointCloud."""
    ply_path = Path(ply_path)
    if not ply_path.exists():
        raise FileNotFoundError(f"PLY file not found: {ply_path}")

    pcd = o3d.io.read_point_cloud(str(ply_path))
    logger.info("Loaded dense PLY %s: %d points", ply_path.name, len(pcd.points))
    return pcd
