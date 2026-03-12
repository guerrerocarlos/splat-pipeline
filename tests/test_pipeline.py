"""Tests for the splat-pipeline that do not require COLMAP or ffmpeg."""
from __future__ import annotations
import tempfile
import time
from pathlib import Path

import open3d as o3d
import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Utility tests
# ---------------------------------------------------------------------------

class TestUtils:
    def test_ensure_dir_creates_nested(self, tmp_path: Path) -> None:
        from pipeline.utils import ensure_dir

        target = tmp_path / "a" / "b" / "c"
        result = ensure_dir(target)
        assert result == target
        assert target.is_dir()

    def test_ensure_dir_idempotent(self, tmp_path: Path) -> None:
        from pipeline.utils import ensure_dir

        ensure_dir(tmp_path)
        ensure_dir(tmp_path)  # should not raise

    def test_elapsed_str_seconds(self) -> None:
        from pipeline.utils import elapsed_str

        start = time.time() - 5.0
        result = elapsed_str(start)
        assert result.endswith("s")
        assert "." in result

    def test_elapsed_str_minutes(self) -> None:
        from pipeline.utils import elapsed_str

        start = time.time() - 90.0
        result = elapsed_str(start)
        assert "m" in result

    def test_elapsed_str_hours(self) -> None:
        from pipeline.utils import elapsed_str

        start = time.time() - 3700.0
        result = elapsed_str(start)
        assert "h" in result

    def test_check_command_raises_for_missing(self) -> None:
        from pipeline.utils import check_command

        with pytest.raises(RuntimeError, match="not found"):
            check_command("__definitely_not_a_real_command_xyz__")

    def test_check_command_passes_for_python(self) -> None:
        from pipeline.utils import check_command

        # python3 or python should be available in the test environment
        import shutil
        available = shutil.which("python3") or shutil.which("python")
        if available is None:
            pytest.skip("python not on PATH")
        cmd = "python3" if shutil.which("python3") else "python"
        check_command(cmd)  # should not raise


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestConfig:
    def test_default_config(self) -> None:
        from config import PipelineConfig

        cfg = PipelineConfig()
        assert cfg.fps == 2
        assert cfg.max_frames == 300
        assert cfg.colmap_mode == "sequential"
        assert cfg.formats == ["ply"]
        assert cfg.outlier_removal is True

    def test_from_yaml(self, tmp_path: Path) -> None:
        from config import PipelineConfig

        yaml_content = "fps: 5\nmin_sharpness: 50.0\nformats:\n  - ply\n  - sog\n"
        config_file = tmp_path / "test.yaml"
        config_file.write_text(yaml_content, encoding="utf-8")

        cfg = PipelineConfig.from_yaml(config_file)
        assert cfg.fps == 5
        assert cfg.min_sharpness == 50.0
        assert cfg.formats == ["ply", "sog"]
        # Defaults preserved for unspecified keys
        assert cfg.max_frames == 300

    def test_from_yaml_empty_file(self, tmp_path: Path) -> None:
        from config import PipelineConfig

        config_file = tmp_path / "empty.yaml"
        config_file.write_text("", encoding="utf-8")
        cfg = PipelineConfig.from_yaml(config_file)
        assert cfg.fps == 2  # default

    def test_default_config_file_loads(self) -> None:
        """The bundled default.yaml should be parseable."""
        from config import DEFAULT_CONFIG_PATH, PipelineConfig

        if DEFAULT_CONFIG_PATH.exists():
            cfg = PipelineConfig.from_yaml(DEFAULT_CONFIG_PATH)
            assert cfg.fps > 0
        else:
            pytest.skip("default.yaml not found")


# ---------------------------------------------------------------------------
# Frame selection tests
# ---------------------------------------------------------------------------

def _make_test_image(path: Path, value: int = 128, size: int = 64) -> None:
    """Write a solid-colour JPEG for testing."""
    import cv2

    img = np.full((size, size, 3), value, dtype=np.uint8)
    # Add some texture to ensure measurable sharpness
    img[::4, ::4] = 0
    cv2.imwrite(str(path), img)


def _make_blurry_image(path: Path, size: int = 64) -> None:
    """Write a heavily blurred (low sharpness) JPEG for testing."""
    import cv2

    img = np.full((size, size, 3), 128, dtype=np.uint8)
    blurred = cv2.GaussianBlur(img, (31, 31), 20)
    cv2.imwrite(str(path), blurred)


def _make_dark_image(path: Path, size: int = 64) -> None:
    """Write a near-black JPEG for testing."""
    import cv2

    img = np.full((size, size, 3), 2, dtype=np.uint8)
    cv2.imwrite(str(path), img)


class TestFrameSelection:
    def test_empty_input(self) -> None:
        from pipeline.select_frames import select_frames

        result = select_frames([], min_sharpness=10.0, duplicate_threshold=0.95)
        assert result == []

    def test_keeps_sharp_frames(self, tmp_path: Path) -> None:
        from pipeline.select_frames import select_frames

        frames = []
        for i in range(5):
            p = tmp_path / f"frame_{i:06d}.jpg"
            _make_test_image(p, value=100 + i * 10)
            frames.append(p)

        selected = select_frames(frames, min_sharpness=1.0, duplicate_threshold=0.999)
        assert len(selected) > 0

    def test_rejects_blurry_frames(self, tmp_path: Path) -> None:
        from pipeline.select_frames import select_frames

        blurry = tmp_path / "blurry.jpg"
        _make_blurry_image(blurry)

        selected = select_frames([blurry], min_sharpness=500.0, duplicate_threshold=0.95)
        assert len(selected) == 0

    def test_rejects_dark_frames(self, tmp_path: Path) -> None:
        from pipeline.select_frames import select_frames

        dark = tmp_path / "dark.jpg"
        _make_dark_image(dark)

        selected = select_frames([dark], min_sharpness=1.0, duplicate_threshold=0.95)
        assert len(selected) == 0

    def test_copies_to_output_dir(self, tmp_path: Path) -> None:
        from pipeline.select_frames import select_frames

        src_dir = tmp_path / "src"
        dst_dir = tmp_path / "dst"
        src_dir.mkdir()

        frames = []
        for i in range(3):
            p = src_dir / f"frame_{i:06d}.jpg"
            _make_test_image(p, value=80 + i * 30)
            frames.append(p)

        selected = select_frames(
            frames,
            min_sharpness=1.0,
            duplicate_threshold=0.999,
            output_dir=dst_dir,
        )
        for p in selected:
            assert p.parent == dst_dir
            assert p.exists()

    def test_compute_sharpness_returns_float(self, tmp_path: Path) -> None:
        from pipeline.select_frames import compute_sharpness

        img_path = tmp_path / "img.jpg"
        _make_test_image(img_path)
        sharpness = compute_sharpness(img_path)
        assert isinstance(sharpness, float)
        assert sharpness >= 0.0

    def test_compute_sharpness_raises_on_missing(self, tmp_path: Path) -> None:
        from pipeline.select_frames import compute_sharpness

        with pytest.raises(ValueError):
            compute_sharpness(tmp_path / "nonexistent.jpg")

    def test_histogram_similarity_identical(self, tmp_path: Path) -> None:
        from pipeline.select_frames import compute_histogram_similarity

        img_path = tmp_path / "img.jpg"
        _make_test_image(img_path)
        sim = compute_histogram_similarity(img_path, img_path)
        assert sim > 0.99

    def test_histogram_similarity_different(self, tmp_path: Path) -> None:
        from pipeline.select_frames import compute_histogram_similarity

        img1 = tmp_path / "img1.jpg"
        img2 = tmp_path / "img2.jpg"
        _make_test_image(img1, value=20)
        _make_test_image(img2, value=220)
        sim = compute_histogram_similarity(img1, img2)
        assert 0.0 <= sim <= 1.0


# ---------------------------------------------------------------------------
# PLY exporter tests
# ---------------------------------------------------------------------------

def _make_test_pcd(n: int = 100, with_colors: bool = True) -> o3d.geometry.PointCloud:
    """Create a synthetic Open3D PointCloud for testing."""
    pcd = o3d.geometry.PointCloud()
    rng = np.random.default_rng(42)
    points = rng.random((n, 3)).astype(np.float64)
    pcd.points = o3d.utility.Vector3dVector(points)
    if with_colors:
        colors = rng.random((n, 3)).astype(np.float64)
        pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


class TestPLYExporter:
    def test_export_creates_file(self, tmp_path: Path) -> None:
        from pipeline.exporters.ply_exporter import PLYExporter

        pcd = _make_test_pcd()
        out = tmp_path / "test.ply"
        exporter = PLYExporter()
        exporter.export(pcd, out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_export_format_name(self) -> None:
        from pipeline.exporters.ply_exporter import PLYExporter

        assert PLYExporter().get_format_name() == "PLY"

    def test_export_creates_parent_dir(self, tmp_path: Path) -> None:
        from pipeline.exporters.ply_exporter import PLYExporter

        pcd = _make_test_pcd()
        out = tmp_path / "subdir" / "nested" / "test.ply"
        PLYExporter().export(pcd, out)
        assert out.exists()

    def test_roundtrip_point_count(self, tmp_path: Path) -> None:
        from pipeline.exporters.ply_exporter import PLYExporter

        pcd = _make_test_pcd(n=50)
        out = tmp_path / "roundtrip.ply"
        PLYExporter().export(pcd, out)

        loaded = o3d.io.read_point_cloud(str(out))
        assert len(loaded.points) == 50


# ---------------------------------------------------------------------------
# Placeholder exporter tests
# ---------------------------------------------------------------------------

class TestPlaceholderExporters:
    @pytest.mark.parametrize("exporter_class,ext", [
        ("SOGExporter", ".sog"),
        ("SSOGExporter", ".ssog"),
        ("LCCExporter", ".lcc"),
    ])
    def test_placeholder_creates_files(
        self, tmp_path: Path, exporter_class: str, ext: str
    ) -> None:
        import importlib
        module = importlib.import_module("pipeline.exporters")
        cls = getattr(module, exporter_class)
        exporter = cls()
        pcd = _make_test_pcd()
        out = tmp_path / f"test{ext}"
        exporter.export(pcd, out)
        # Placeholder creates .npy and .json files
        npy = Path(str(out) + ".npy")
        json_f = out.with_suffix(ext + ".json")
        assert npy.exists()
        assert json_f.exists()


# ---------------------------------------------------------------------------
# Point cloud stats tests
# ---------------------------------------------------------------------------

class TestPointcloudStats:
    def test_stats_empty_pcd(self) -> None:
        import open3d as o3d
        from pipeline.pointcloud import get_pointcloud_stats

        pcd = o3d.geometry.PointCloud()
        stats = get_pointcloud_stats(pcd)
        assert stats["point_count"] == 0
        assert stats["bounding_box"] is None

    def test_stats_non_empty(self) -> None:
        from pipeline.pointcloud import get_pointcloud_stats

        pcd = _make_test_pcd(n=10)
        stats = get_pointcloud_stats(pcd)
        assert stats["point_count"] == 10
        assert stats["has_colors"] is True
        assert stats["bounding_box"] is not None
        assert len(stats["bounding_box"]["min"]) == 3
