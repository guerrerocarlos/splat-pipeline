"""Shared utilities for the splat-pipeline."""
from __future__ import annotations
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)

SETUP_HINTS = {
    "ffmpeg": "Install ffmpeg: sudo apt-get install ffmpeg  (or brew install ffmpeg on macOS)",
    "colmap": (
        "Install COLMAP: https://colmap.github.io/install.html  "
        "or  sudo apt-get install colmap"
    ),
}


def setup_logging(output_dir: Path, debug: bool = False) -> None:
    """Configure root logger to write to console and a log file."""
    output_dir = Path(output_dir)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    level = logging.DEBUG if debug else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handlers: List[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
    ]
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)
    logger.debug("Logging initialised. Log file: %s", log_file)


def check_command(cmd: str) -> None:
    """Raise RuntimeError if *cmd* is not available on PATH."""
    if shutil.which(cmd) is None:
        hint = SETUP_HINTS.get(cmd, f"Please install '{cmd}' and ensure it is on your PATH.")
        raise RuntimeError(f"Required command '{cmd}' not found. {hint}")


def run_command(
    cmd: List[str],
    cwd: Optional[Union[str, Path]] = None,
    capture: bool = True,
) -> subprocess.CompletedProcess:
    """Run *cmd* as a subprocess, raising on non-zero exit."""
    logger.debug("Running: %s", " ".join(str(c) for c in cmd))
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=capture,
        text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() if result.stderr else ""
        stdout = result.stdout.strip() if result.stdout else ""
        detail = stderr or stdout or "(no output)"
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(str(c) for c in cmd)}\n{detail}"
        )
    if result.stdout:
        logger.debug(result.stdout.strip())
    return result


def elapsed_str(start_time: float) -> str:
    """Return human-readable elapsed time since *start_time* (from time.time())."""
    elapsed = time.time() - start_time
    if elapsed < 60:
        return f"{elapsed:.1f}s"
    minutes, seconds = divmod(int(elapsed), 60)
    if minutes < 60:
        return f"{minutes}m {seconds}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {seconds}s"


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create *path* (and parents) if it doesn't exist. Returns Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
