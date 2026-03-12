# splat-pipeline

A production-quality 3D reconstruction pipeline that converts a video file into a processed point cloud, with support for multiple export formats.

## Pipeline Overview

```
Video file
    │
    ▼
[1] Frame Extraction   (ffmpeg)
    │  Extract frames at configurable FPS
    │
    ▼
[2] Frame Selection    (OpenCV)
    │  Filter: dark frames, blurry frames, near-duplicates
    │
    ▼
[3] COLMAP Reconstruction
    │  Feature extraction → matching → sparse SfM
    │  Optional: dense reconstruction (patch-match stereo + fusion)
    │
    ▼
[4] Point Cloud Processing  (Open3D)
    │  Outlier removal, voxel downsampling, normal estimation
    │
    ▼
[5] Export
       PLY (default) · SOG · SSOG · LCC
```

## Requirements

- Python 3.11+
- [ffmpeg](https://ffmpeg.org/download.html)
- [COLMAP](https://colmap.github.io/install.html)

## Installation

```bash
git clone https://github.com/your-org/splat-pipeline.git
cd splat-pipeline
pip install -r requirements.txt
# or install as a package:
pip install -e .
```

## Quick Start

```bash
python main.py /path/to/video.mp4 /path/to/output_dir
```

Or use the example shell script:

```bash
chmod +x scripts/run_example.sh
./scripts/run_example.sh /path/to/video.mp4 ./output
```

## CLI Reference

```
usage: splat-pipeline [-h] [--config YAML]
                      [--fps FPS] [--max-frames MAX_FRAMES] [--resize-max-width RESIZE_MAX_WIDTH]
                      [--min-sharpness MIN_SHARPNESS] [--duplicate-threshold DUPLICATE_THRESHOLD]
                      [--colmap-mode {sequential,exhaustive}] [--dense] [--use-gpu]
                      [--no-outlier-removal] [--voxel-size VOXEL_SIZE]
                      [--formats {ply,sog,ssog,lcc} [...]]
                      [--debug]
                      video output

positional arguments:
  video                 Path to the input video file (mp4, mov, avi, …)
  output                Output directory where all pipeline artefacts will be written

optional arguments:
  --config YAML         Path to a YAML config file. CLI flags override file values.
  --fps FPS             Frame extraction rate (frames per second). [default: 2]
  --max-frames N        Maximum number of frames to extract. [default: 300]
  --resize-max-width W  Resize frames to this maximum width. [default: 1920]
  --min-sharpness F     Minimum Laplacian variance for sharpness filter. [default: 100.0]
  --duplicate-threshold Histogram similarity threshold for duplicate detection. [default: 0.95]
  --colmap-mode MODE    COLMAP matching mode: sequential or exhaustive. [default: sequential]
  --dense               Run dense reconstruction (slow). [default: false]
  --use-gpu             Enable GPU acceleration in COLMAP. [default: false]
  --no-outlier-removal  Disable statistical outlier removal.
  --voxel-size F        Voxel size for downsampling (0 = disabled). [default: 0.01]
  --formats FORMAT ...  Export formats: ply sog ssog lcc. [default: ply]
  --debug               Enable debug logging.
```

## Configuration File

You can supply a YAML configuration file with `--config`. CLI arguments override file values.

```yaml
# configs/default.yaml
fps: 2
max_frames: 300
resize_max_width: 1920
min_sharpness: 100.0
duplicate_threshold: 0.95
colmap_mode: sequential
dense: false
use_gpu: false
debug: false
outlier_removal: true
voxel_size: 0.01
formats:
  - ply
```

## Output Directory Structure

```
output_dir/
├── logs/
│   └── pipeline.log
├── frames_raw/
│   └── frame_000001.jpg  …
├── frames_selected/
│   └── frame_000000.jpg  …
├── colmap/
│   ├── database.db
│   ├── sparse/
│   │   └── 0/
│   └── dense/            (if --dense)
├── reconstruction/
│   └── reconstruction.ply
└── exports/
    ├── manifest.json
    └── reconstruction.ply
```

## Export Formats

| Format | Status      | Notes |
|--------|-------------|-------|
| PLY    | ✅ Full      | Stanford PLY via Open3D |
| SOG    | ⚠️ Placeholder | Saves NumPy binary + JSON manifest |
| SSOG   | ⚠️ Placeholder | Saves NumPy binary + JSON manifest |
| LCC    | ⚠️ Placeholder | Saves NumPy binary + JSON manifest |

> **Note:** SOG, SSOG, and LCC are placeholder exporters. Replace the `export()` method in the respective exporter class with your real serialisation logic.

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## Development

```
splat-pipeline/
├── config.py                    # Configuration dataclass + YAML loading
├── main.py                      # CLI entry point and pipeline orchestration
├── pipeline/
│   ├── utils.py                 # Shared utilities (logging, subprocess, etc.)
│   ├── extract_frames.py        # ffmpeg frame extraction
│   ├── select_frames.py         # Quality filtering (sharpness, duplicates)
│   ├── run_colmap.py            # COLMAP CLI wrapper
│   ├── dense_reconstruct.py     # Dense reconstruction helpers
│   ├── pointcloud.py            # Point cloud loading and processing
│   └── exporters/
│       ├── base.py              # Abstract exporter interface
│       ├── ply_exporter.py      # PLY exporter (Open3D)
│       ├── sog_exporter.py      # SOG placeholder exporter
│       ├── ssog_exporter.py     # SSOG placeholder exporter
│       └── lcc_exporter.py      # LCC placeholder exporter
├── configs/
│   └── default.yaml             # Default configuration values
├── scripts/
│   └── run_example.sh           # Example shell script
└── tests/
    └── test_pipeline.py         # Unit tests
```

## License

MIT
