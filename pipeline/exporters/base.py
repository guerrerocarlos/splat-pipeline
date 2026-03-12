"""Abstract base class for all point cloud exporters."""
from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import open3d as o3d


class BaseExporter(ABC):
    """Abstract exporter interface."""

    @abstractmethod
    def export(
        self,
        pcd: o3d.geometry.PointCloud,
        output_path: Path,
        metadata: Optional[dict] = None,
    ) -> None:
        """Export *pcd* to *output_path*.

        Parameters
        ----------
        pcd:
            The Open3D PointCloud to export.
        output_path:
            Destination file path (directory must exist).
        metadata:
            Optional metadata dict to embed or companion-save.
        """

    def get_format_name(self) -> str:
        """Return a human-readable format name."""
        return self.__class__.__name__
