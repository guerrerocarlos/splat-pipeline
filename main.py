"""CLI entry point for the splat-pipeline 3D reconstruction pipeline."""
from __future__ import annotations
import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="splat-pipeline",
        description="3D reconstruction pipeline: video → frames → COLMAP → point cloud → export",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required positional arguments
    parser.add_argument(
        "video",
        type=Path,
        help="Path to the input video file (mp4, mov, avi, …).",
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Output directory where all pipeline artefacts will be written.",
    )

    # Optional: config file
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        metavar="YAML",
        help="Path to a YAML config file. CLI flags override file values.",
    )

    # Frame extraction
    grp_extract = parser.add_argument_group("Frame extraction")
    grp_extract.add_argument(
        "--fps", type=int, default=None,
        help="Frame extraction rate (frames per second).",
    )
    grp_extract.add_argument(
        "--max-frames", type=int, default=None, dest="max_frames",
        help="Maximum number of frames to extract.",
    )
    grp_extract.add_argument(
        "--resize-max-width", type=int, default=None, dest="resize_max_width",
        help="Resize frames to this maximum width (aspect ratio preserved).",
    )

    # Frame selection
    grp_select = parser.add_argument_group("Frame selection")
    grp_select.add_argument(
        "--min-sharpness", type=float, default=None, dest="min_sharpness",
        help="Minimum Laplacian variance for sharpness filtering.",
    )
    grp_select.add_argument(
        "--duplicate-threshold", type=float, default=None, dest="duplicate_threshold",
        help="Histogram similarity threshold above which frames are considered duplicates.",
    )

    # COLMAP
    grp_colmap = parser.add_argument_group("COLMAP reconstruction")
    grp_colmap.add_argument(
        "--colmap-mode", choices=["sequential", "exhaustive"], default=None,
        dest="colmap_mode",
        help="COLMAP feature matching mode.",
    )
    grp_colmap.add_argument(
        "--dense", action="store_true", default=None,
        help="Run dense reconstruction after sparse SfM (slow, requires GPU for best results).",
    )
    grp_colmap.add_argument(
        "--use-gpu", action="store_true", default=None, dest="use_gpu",
        help="Enable GPU acceleration in COLMAP and dense reconstruction.",
    )

    # Point cloud processing
    grp_pc = parser.add_argument_group("Point cloud processing")
    grp_pc.add_argument(
        "--no-outlier-removal", action="store_true", default=None,
        dest="no_outlier_removal",
        help="Disable statistical outlier removal.",
    )
    grp_pc.add_argument(
        "--voxel-size", type=float, default=None, dest="voxel_size",
        help="Voxel size for downsampling (0 = no downsampling).",
    )

    # Export
    grp_export = parser.add_argument_group("Export")
    grp_export.add_argument(
        "--formats", nargs="+", default=None,
        choices=["ply", "sog", "ssog", "lcc"],
        help="Output formats to export.",
    )

    # Misc
    parser.add_argument(
        "--debug", action="store_true", default=None,
        help="Enable debug logging.",
    )

    return parser


def _get_exporter(fmt: str):
    """Return the exporter instance for *fmt*."""
    from pipeline.exporters import PLYExporter, SOGExporter, SSOGExporter, LCCExporter

    mapping = {
        "ply": PLYExporter(),
        "sog": SOGExporter(),
        "ssog": SSOGExporter(),
        "lcc": LCCExporter(),
    }
    exporter = mapping.get(fmt.lower())
    if exporter is None:
        raise ValueError(f"Unknown export format: {fmt!r}")
    return exporter


def main(argv: Optional[List[str]] = None) -> int:
    """Main pipeline entry point. Returns exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------ #
    # 1. Setup output directory structure & logging                       #
    # ------------------------------------------------------------------ #
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    from pipeline.utils import setup_logging, check_command, elapsed_str, ensure_dir
    from config import PipelineConfig

    # Temporary basic logging until setup_logging is called
    logging.basicConfig(
        level=logging.DEBUG if (args.debug or False) else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Load full config
    cfg = PipelineConfig.from_args(args, config_path=args.config)

    # Re-initialise logging with proper file handler now that output_dir exists
    # Remove existing handlers first to avoid duplicates
    root_logger = logging.getLogger()
    for h in root_logger.handlers[:]:
        root_logger.removeHandler(h)
    setup_logging(output_dir, debug=cfg.debug)

    logger.info("=" * 60)
    logger.info("splat-pipeline  |  3D Reconstruction Pipeline")
    logger.info("=" * 60)
    logger.info("Input video : %s", args.video)
    logger.info("Output dir  : %s", output_dir)
    logger.info("Config      : %s", args.config or "defaults")
    logger.info("Formats     : %s", cfg.formats)

    pipeline_start = time.time()

    # Stage tracking – initialised to safe defaults before each stage runs
    frames_extracted_count: int = 0
    frames_selected_count: int = 0
    colmap_ok: bool = False

    # Define sub-directories
    frames_raw_dir = ensure_dir(output_dir / "frames_raw")
    frames_selected_dir = ensure_dir(output_dir / "frames_selected")
    colmap_dir = ensure_dir(output_dir / "colmap")
    reconstruction_dir = ensure_dir(output_dir / "reconstruction")
    exports_dir = ensure_dir(output_dir / "exports")

    # ------------------------------------------------------------------ #
    # 2. Pre-flight checks                                                #
    # ------------------------------------------------------------------ #
    try:
        check_command("ffmpeg")
    except RuntimeError as exc:
        logger.error("Pre-flight check failed: %s", exc)
        return 1

    video_path = Path(args.video)
    if not video_path.exists():
        logger.error("Video file not found: %s", video_path)
        return 1

    # ------------------------------------------------------------------ #
    # 3. Frame extraction                                                 #
    # ------------------------------------------------------------------ #
    logger.info("--- Stage 1: Frame extraction ---")
    stage_start = time.time()
    try:
        from pipeline.extract_frames import extract_frames

        raw_frames = extract_frames(
            video_path=video_path,
            output_dir=frames_raw_dir,
            fps=cfg.fps,
            max_frames=cfg.max_frames if cfg.max_frames > 0 else None,
            resize_max_width=cfg.resize_max_width if cfg.resize_max_width > 0 else None,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("Frame extraction failed: %s", exc)
        return 1

    logger.info("Stage 1 complete in %s. Extracted %d frames.", elapsed_str(stage_start), len(raw_frames))
    frames_extracted_count = len(raw_frames)

    # ------------------------------------------------------------------ #
    # 4. Frame selection                                                  #
    # ------------------------------------------------------------------ #
    logger.info("--- Stage 2: Frame selection ---")
    stage_start = time.time()
    try:
        from pipeline.select_frames import select_frames

        selected_frames = select_frames(
            frame_paths=raw_frames,
            min_sharpness=cfg.min_sharpness,
            duplicate_threshold=cfg.duplicate_threshold,
            output_dir=frames_selected_dir,
        )
    except Exception as exc:
        logger.error("Frame selection failed: %s", exc)
        return 1

    if not selected_frames:
        logger.error(
            "No frames passed quality filtering. "
            "Try lowering --min-sharpness or --duplicate-threshold."
        )
        return 1

    logger.info(
        "Stage 2 complete in %s. Selected %d / %d frames.",
        elapsed_str(stage_start), len(selected_frames), len(raw_frames),
    )
    frames_selected_count = len(selected_frames)

    # ------------------------------------------------------------------ #
    # 5. COLMAP reconstruction                                            #
    # ------------------------------------------------------------------ #
    logger.info("--- Stage 3: COLMAP reconstruction ---")
    stage_start = time.time()

    try:
        check_command("colmap")
    except RuntimeError as exc:
        logger.warning("COLMAP not available, skipping reconstruction: %s", exc)
        colmap_ok = False
    else:
        colmap_ok = True

    pcd = None

    if colmap_ok:
        try:
            from pipeline.run_colmap import ColmapRunner, ColmapError

            runner = ColmapRunner(
                workspace_dir=colmap_dir,
                image_dir=frames_selected_dir,
                use_gpu=cfg.use_gpu,
            )
            runner.extract_features()
            runner.match_features(mode=cfg.colmap_mode)
            runner.sparse_reconstruct()

            if cfg.dense:
                runner.undistort_images()
                runner.dense_reconstruct()

            logger.info("Stage 3 complete in %s.", elapsed_str(stage_start))
            colmap_ok = True

        except Exception as exc:
            logger.error("COLMAP reconstruction failed: %s", exc)
            logger.warning("Skipping point cloud processing and export.")
            colmap_ok = False

    # ------------------------------------------------------------------ #
    # 6. Point cloud loading & processing                                 #
    # ------------------------------------------------------------------ #
    if colmap_ok:
        logger.info("--- Stage 4: Point cloud processing ---")
        stage_start = time.time()

        try:
            from pipeline.dense_reconstruct import (
                get_sparse_pointcloud_path,
                get_dense_pointcloud_path,
            )
            from pipeline.pointcloud import (
                load_colmap_sparse,
                load_ply,
                process_pointcloud,
                get_pointcloud_stats,
            )

            if cfg.dense:
                dense_ply = get_dense_pointcloud_path(colmap_dir)
                if dense_ply:
                    pcd = load_ply(dense_ply)
                else:
                    logger.warning("Dense PLY not found, falling back to sparse.")

            if pcd is None:
                sparse_pts = get_sparse_pointcloud_path(colmap_dir)
                if sparse_pts:
                    pcd = load_colmap_sparse(sparse_pts.parent)
                else:
                    logger.error("No COLMAP reconstruction output found in %s", colmap_dir)

            if pcd is not None:
                pcd = process_pointcloud(
                    pcd,
                    outlier_removal=cfg.outlier_removal,
                    voxel_size=cfg.voxel_size if cfg.voxel_size > 0 else None,
                )
                stats = get_pointcloud_stats(pcd)
                logger.info("Point cloud stats: %s", stats)
                logger.info("Stage 4 complete in %s.", elapsed_str(stage_start))

                # Save processed point cloud for reference
                import open3d as o3d
                processed_ply = reconstruction_dir / "reconstruction.ply"
                o3d.io.write_point_cloud(str(processed_ply), pcd)
                logger.info("Saved processed point cloud: %s", processed_ply)

        except Exception as exc:
            logger.error("Point cloud processing failed: %s", exc)
            pcd = None

    # ------------------------------------------------------------------ #
    # 7. Export                                                           #
    # ------------------------------------------------------------------ #
    exported_files: List[str] = []

    if pcd is not None:
        logger.info("--- Stage 5: Exporting formats: %s ---", cfg.formats)
        stage_start = time.time()

        for fmt in cfg.formats:
            try:
                exporter = _get_exporter(fmt)
                out_path = exports_dir / f"reconstruction.{fmt}"
                exporter.export(pcd, out_path, metadata={"source_video": str(video_path)})
                exported_files.append(str(out_path))
                logger.info("Exported %s: %s", exporter.get_format_name(), out_path)
            except Exception as exc:
                logger.error("Export to %s failed: %s", fmt, exc)

        logger.info("Stage 5 complete in %s.", elapsed_str(stage_start))
    else:
        logger.warning("No point cloud available – skipping export stage.")

    # ------------------------------------------------------------------ #
    # 8. Write manifest                                                   #
    # ------------------------------------------------------------------ #
    manifest = {
        "pipeline_version": "0.1.0",
        "input_video": str(video_path),
        "output_dir": str(output_dir),
        "config": {
            "fps": cfg.fps,
            "max_frames": cfg.max_frames,
            "resize_max_width": cfg.resize_max_width,
            "min_sharpness": cfg.min_sharpness,
            "duplicate_threshold": cfg.duplicate_threshold,
            "colmap_mode": cfg.colmap_mode,
            "dense": cfg.dense,
            "use_gpu": cfg.use_gpu,
            "outlier_removal": cfg.outlier_removal,
            "voxel_size": cfg.voxel_size,
            "formats": cfg.formats,
        },
        "stages": {
            "frames_extracted": frames_extracted_count,
            "frames_selected": frames_selected_count,
            "colmap_completed": colmap_ok,
            "pointcloud_processed": pcd is not None,
        },
        "exported_files": exported_files,
        "total_elapsed": elapsed_str(pipeline_start),
    }

    manifest_path = exports_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Manifest written: %s", manifest_path)

    logger.info("=" * 60)
    logger.info("Pipeline complete in %s", elapsed_str(pipeline_start))
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
