"""Configuration management for the splat-pipeline."""
from __future__ import annotations
import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).parent / "configs" / "default.yaml"


@dataclass
class PipelineConfig:
    fps: int = 2
    max_frames: int = 300
    resize_max_width: int = 1920
    min_sharpness: float = 100.0
    duplicate_threshold: float = 0.95
    colmap_mode: str = "sequential"
    dense: bool = False
    use_gpu: bool = False
    debug: bool = False
    outlier_removal: bool = True
    voxel_size: float = 0.01
    formats: List[str] = field(default_factory=lambda: ["ply"])

    @classmethod
    def from_yaml(cls, config_path: Path) -> "PipelineConfig":
        """Load config from a YAML file."""
        with open(config_path, "r") as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_args(cls, args: argparse.Namespace, config_path: Optional[Path] = None) -> "PipelineConfig":
        """Build config from YAML file with CLI arg overrides."""
        path = config_path or DEFAULT_CONFIG_PATH
        if path.exists():
            cfg = cls.from_yaml(path)
        else:
            logger.warning("Config file %s not found, using defaults.", path)
            cfg = cls()
        # Override with CLI args if provided
        overrides = {
            "fps": args.fps,
            "max_frames": args.max_frames,
            "resize_max_width": args.resize_max_width,
            "min_sharpness": args.min_sharpness,
            "duplicate_threshold": args.duplicate_threshold,
            "colmap_mode": args.colmap_mode,
            "dense": args.dense,
            "use_gpu": args.use_gpu,
            "debug": args.debug,
            "outlier_removal": (not args.no_outlier_removal) if args.no_outlier_removal is not None else None,
            "voxel_size": args.voxel_size,
            "formats": args.formats,
        }
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg
