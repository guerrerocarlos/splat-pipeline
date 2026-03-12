#!/usr/bin/env bash
# run_example.sh – Example invocation of the splat-pipeline.
#
# Usage:
#   ./scripts/run_example.sh /path/to/video.mp4 /path/to/output_dir
#
# Prerequisites:
#   - Python 3.11+ with dependencies installed:  pip install -r requirements.txt
#   - ffmpeg available on PATH
#   - COLMAP available on PATH  (optional – reconstruction is skipped if absent)

set -euo pipefail

VIDEO="${1:-}"
OUTPUT="${2:-./output}"

if [[ -z "$VIDEO" ]]; then
    echo "Usage: $0 <video_file> [output_dir]"
    echo ""
    echo "Example:"
    echo "  $0 footage/my_scene.mp4 output/my_scene"
    exit 1
fi

if [[ ! -f "$VIDEO" ]]; then
    echo "Error: video file not found: $VIDEO"
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

echo "======================================"
echo "  splat-pipeline example run"
echo "======================================"
echo "  Video  : $VIDEO"
echo "  Output : $OUTPUT"
echo "======================================"

python "$REPO_ROOT/main.py" \
    "$VIDEO" \
    "$OUTPUT" \
    --fps 2 \
    --max-frames 300 \
    --resize-max-width 1920 \
    --min-sharpness 100.0 \
    --duplicate-threshold 0.95 \
    --colmap-mode sequential \
    --voxel-size 0.01 \
    --formats ply \
    "$@"

echo ""
echo "Pipeline finished. Results are in: $OUTPUT"
echo "See $OUTPUT/exports/manifest.json for a summary."
