"""Extract frames from a video file using ffmpeg."""
from __future__ import annotations
import logging
import subprocess
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


def extract_frames(
    video_path: Path,
    output_dir: Path,
    fps: int = 2,
    max_frames: Optional[int] = None,
    resize_max_width: Optional[int] = None,
) -> List[Path]:
    """Extract frames from *video_path* at *fps* frames-per-second using ffmpeg.

    Parameters
    ----------
    video_path:
        Path to the input .mp4 (or any ffmpeg-supported) video.
    output_dir:
        Directory where frames will be saved as ``frame_%06d.jpg``.
    fps:
        Target extraction rate in frames per second.
    max_frames:
        Hard limit on the total number of extracted frames.
    resize_max_width:
        If given, resize frames so width ≤ this value (aspect ratio preserved).

    Returns
    -------
    List[Path]
        Sorted list of extracted frame paths.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Build vf filter chain
    vf_parts: List[str] = [f"fps={fps}"]
    if resize_max_width:
        # Scale so width ≤ resize_max_width; keep aspect ratio; make divisible by 2
        vf_parts.append(
            f"scale='min({resize_max_width},iw)':-2"
        )

    vf = ",".join(vf_parts)
    output_pattern = str(output_dir / "frame_%06d.jpg")

    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vf", vf,
        "-q:v", "2",
    ]

    if max_frames:
        cmd += ["-vframes", str(max_frames)]

    cmd.append(output_pattern)

    logger.info("Extracting frames from %s at %d fps …", video_path.name, fps)
    logger.debug("ffmpeg command: %s", " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}):\n{result.stderr.strip()}"
        )

    frames = sorted(output_dir.glob("frame_*.jpg"))
    logger.info("Extracted %d frames to %s", len(frames), output_dir)

    if not frames:
        raise RuntimeError(
            "No frames were extracted. "
            "Check that the video file is valid and ffmpeg is installed correctly."
        )

    return frames
