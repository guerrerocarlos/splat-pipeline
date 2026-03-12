"""Point cloud loading and processing utilities."""
from __future__ import annotations
import logging
import struct
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# COLMAP binary format parsing
# ---------------------------------------------------------------------------

def _parse_points3D_bin(bin_path: Path) -> o3d.geometry.PointCloud:
    """Parse a COLMAP points3D.bin file and return an Open3D PointCloud.

    Binary layout (little-endian):
        uint64  num_points
        For each point:
            uint64  point3D_id
            float64 x, y, z
            uint8   r, g, b
            float64 error
            uint64  track_length
            (uint32 image_id, uint32 point2D_idx) × track_length
    """
    points = []
    colors = []

    with open(bin_path, "rb") as f:
        num_points = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_points):
            # id
            f.read(8)
            # xyz
            x, y, z = struct.unpack("<ddd", f.read(24))
            # rgb
            r, g, b = struct.unpack("<BBB", f.read(3))
            # error
            f.read(8)
            # track
            track_len = struct.unpack("<Q", f.read(8))[0]
            f.read(8 * track_len)  # (image_id uint32, point2D_idx uint32) pairs

            points.append([x, y, z])
            colors.append([r / 255.0, g / 255.0, b / 255.0])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors, dtype=np.float64))
    return pcd


def _parse_points3D_txt(txt_path: Path) -> o3d.geometry.PointCloud:
    """Parse a COLMAP points3D.txt file and return an Open3D PointCloud."""
    points = []
    colors = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            # POINT3D_ID X Y Z R G B ERROR TRACK[]
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
            points.append([x, y, z])
            colors.append([r / 255.0, g / 255.0, b / 255.0])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.array(colors, dtype=np.float64))
    return pcd


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_colmap_sparse(sparse_dir: Path) -> o3d.geometry.PointCloud:
    """Load a COLMAP sparse points3D file (binary or text) from *sparse_dir*.

    *sparse_dir* may be the directory containing ``points3D.bin/.txt`` or a
    direct path to either file.
    """
    sparse_dir = Path(sparse_dir)

    if sparse_dir.is_file():
        points_file = sparse_dir
    else:
        # Try binary first, then text
        bin_candidate = sparse_dir / "points3D.bin"
        txt_candidate = sparse_dir / "points3D.txt"
        if bin_candidate.exists():
            points_file = bin_candidate
        elif txt_candidate.exists():
            points_file = txt_candidate
        else:
            raise FileNotFoundError(
                f"No points3D.bin or points3D.txt found in {sparse_dir}"
            )

    logger.info("Loading COLMAP sparse points from %s …", points_file.name)
    if points_file.suffix == ".bin":
        pcd = _parse_points3D_bin(points_file)
    else:
        pcd = _parse_points3D_txt(points_file)

    logger.info("Loaded %d sparse points.", len(pcd.points))
    return pcd


def load_ply(ply_path: Path) -> o3d.geometry.PointCloud:
    """Load a PLY file into an Open3D PointCloud."""
    ply_path = Path(ply_path)
    if not ply_path.exists():
        raise FileNotFoundError(f"PLY file not found: {ply_path}")
    pcd = o3d.io.read_point_cloud(str(ply_path))
    logger.info("Loaded PLY %s: %d points", ply_path.name, len(pcd.points))
    return pcd


def process_pointcloud(
    pcd: o3d.geometry.PointCloud,
    outlier_removal: bool = True,
    voxel_size: Optional[float] = None,
    normalize: bool = False,
) -> o3d.geometry.PointCloud:
    """Apply standard post-processing to a point cloud.

    Steps (in order):
    1. Statistical outlier removal (optional).
    2. Voxel downsampling (optional).
    3. Coordinate normalisation (optional).
    4. Normal estimation.
    """
    if len(pcd.points) == 0:
        logger.warning("process_pointcloud received an empty point cloud.")
        return pcd

    if outlier_removal:
        logger.info("Removing statistical outliers …")
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        logger.info("After outlier removal: %d points", len(pcd.points))

    if voxel_size and voxel_size > 0:
        logger.info("Voxel downsampling (size=%.4f) …", voxel_size)
        pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        logger.info("After voxel downsampling: %d points", len(pcd.points))

    if normalize:
        points = np.asarray(pcd.points)
        centroid = points.mean(axis=0)
        points -= centroid
        scale = np.abs(points).max()
        if scale > 0:
            points /= scale
        pcd.points = o3d.utility.Vector3dVector(points)
        logger.info("Normalised point cloud to unit cube.")

    logger.info("Estimating normals …")
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(k=15)

    return pcd


def get_pointcloud_stats(pcd: o3d.geometry.PointCloud) -> dict:
    """Return a dict of basic statistics about *pcd*."""
    if len(pcd.points) == 0:
        return {
            "point_count": 0,
            "has_colors": False,
            "has_normals": False,
            "bounding_box": None,
        }
    bb = pcd.get_axis_aligned_bounding_box()
    return {
        "point_count": len(pcd.points),
        "has_colors": pcd.has_colors(),
        "has_normals": pcd.has_normals(),
        "bounding_box": {
            "min": bb.min_bound.tolist(),
            "max": bb.max_bound.tolist(),
            "extent": (bb.max_bound - bb.min_bound).tolist(),
        },
    }
