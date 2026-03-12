"""PLY exporter using Open3D."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import open3d as o3d

from .base import BaseExporter

logger = logging.getLogger(__name__)


class PLYExporter(BaseExporter):
    """Exports a point cloud to Stanford PLY format via Open3D.

    The output PLY will contain:
    - XYZ coordinates (always)
    - RGB colours  (if the point cloud has colours)
    - Surface normals (if the point cloud has normals)
    """

    def export(
        self,
        pcd: o3d.geometry.PointCloud,
        output_path: Path,
        metadata: Optional[dict] = None,
    ) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        n_points = len(pcd.points)
        has_colors = pcd.has_colors()
        has_normals = pcd.has_normals()

        logger.info(
            "Exporting PLY: %d points, colors=%s, normals=%s → %s",
            n_points, has_colors, has_normals, output_path,
        )

        success = o3d.io.write_point_cloud(
            str(output_path),
            pcd,
            write_ascii=False,
            compressed=False,
        )

        if not success or not output_path.exists():
            raise RuntimeError(f"Open3D failed to write PLY file: {output_path}")

        size_kb = output_path.stat().st_size / 1024
        logger.info(
            "PLY export complete: %s (%.1f KB, %d points)",
            output_path.name, size_kb, n_points,
        )

    def get_format_name(self) -> str:
        return "PLY"
