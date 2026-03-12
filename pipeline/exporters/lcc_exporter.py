"""LCC placeholder exporter.

NOTE: This is a PLACEHOLDER implementation.  The LCC format is proprietary /
not publicly documented.  To produce a real LCC file you must replace the body
of ``LCCExporter.export`` with code that writes data conforming to the actual
LCC binary specification.

What this placeholder does instead:
- Saves ``<stem>.lcc.npy``  – a raw NumPy binary dump of the XYZ (and RGB) arrays.
- Saves ``<stem>.lcc.json`` – a JSON metadata manifest describing the schema.

These files are NOT valid LCC files and cannot be read by an LCC viewer.
"""
from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d

from .base import BaseExporter

logger = logging.getLogger(__name__)

_LCC_SCHEMA_STUB = {
    "format": "LCC",
    "version": "PLACEHOLDER",
    "description": (
        "This file was produced by the splat-pipeline LCCExporter placeholder. "
        "Replace LCCExporter.export() with real LCC serialisation logic."
    ),
    "fields": ["x", "y", "z", "r", "g", "b"],
    "dtype": "float32 for xyz; uint8 for rgb",
}


class LCCExporter(BaseExporter):
    """Placeholder LCC exporter (saves numpy binary + JSON manifest)."""

    def export(
        self,
        pcd: o3d.geometry.PointCloud,
        output_path: Path,
        metadata: Optional[dict] = None,
    ) -> None:
        # ------------------------------------------------------------------ #
        # TODO: Replace this entire method with real LCC serialisation code.  #
        # ------------------------------------------------------------------ #
        output_path = Path(output_path).with_suffix(".lcc")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        points = np.asarray(pcd.points, dtype=np.float32)

        if pcd.has_colors():
            colors = (np.asarray(pcd.colors) * 255).astype(np.uint8)
            data = np.concatenate([points, colors.astype(np.float32) / 255.0], axis=1)
        else:
            data = points

        npy_path = Path(str(output_path) + ".npy")
        np.save(str(npy_path), data)

        manifest = {
            **_LCC_SCHEMA_STUB,
            "point_count": len(pcd.points),
            "has_colors": pcd.has_colors(),
            "has_normals": pcd.has_normals(),
            "metadata": metadata or {},
        }
        manifest_path = output_path.with_suffix(".lcc.json")
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        logger.warning(
            "LCC export is a PLACEHOLDER. Output is a numpy binary, not a real LCC file: %s",
            npy_path,
        )

    def get_format_name(self) -> str:
        return "LCC (placeholder)"
