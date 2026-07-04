# Volleyball Clip

![Demo](docs/demo.gif)

Automatically clip volleyball training videos by keeping segments where **at least one person and the ball are both on screen** on the **original timeline**, or clip by person-only / ball-only modes.

[中文文档](README.md)

## Features

- **`both` (recommended)**: intersection of person mask AND ball mask on the raw timeline
- **Person pipeline**: remove long idle stretches with no person (YOLOv8n)
- **Ball pipeline**: remove stretches where the ball left the frame (VballNet ONNX)
- **Auto-threshold**: `--auto-threshold` picks ball heatmap threshold from one ONNX pass
- Preview JSON, mask cache, debug CSV / timeline PNG

```mermaid
flowchart LR
    subgraph bothPipe [Recommended both]
        V0[Source video] --> YOLO0[YOLOv8n]
        V0 --> ONNX0[VballNet ONNX]
        YOLO0 --> AND[Raw timeline AND]
        ONNX0 --> AND
        AND --> OUT0[clipped_both.mp4]
    end
    subgraph personPipe [Optional person]
        V1[Video] --> YOLO[YOLOv8n]
        YOLO --> OUT1[clipped.mp4]
    end
    subgraph ballPipe [Optional ball]
        V2[Video] --> ONNX[VballNet ONNX]
        ONNX --> OUT2[clipped_ball.mp4]
    end
```

## Pipeline modes

| Mode | Command | Semantics |
|------|---------|-----------|
| **both** (default) | `volleyball-clip both` | Person and ball masks padded/filtered separately, then **AND** on original timeline |
| person | `volleyball-clip person` | Keep frames with at least one person |
| ball | `volleyball-clip ball` | Keep frames with ball on screen |
| Sequential (alternative) | person then ball on output | Operates on **compressed** timeline; **not equivalent** to `both` |

## Requirements

- Python 3.9+
- FFmpeg with HEVC decode support for iPhone / Mac source files

| Platform | Install FFmpeg |
|----------|----------------|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Linux | `sudo apt install ffmpeg` |

On Windows, the tool prefers the Gyan FFmpeg build installed via winget.

## Installation

1. **Python 3.9+**
2. **Clone and install Python dependencies**

```bash
git clone https://github.com/YUFei-JI-1/volleyball_clip.git
cd volleyball_clip
pip install -r requirements.txt
```

3. **Install FFmpeg** (see table above)
4. **Install this package**

```bash
pip install -e .
```

5. **Verify bundled assets** (model + demo; usually included after clone)

```bash
python scripts/download_assets.py --no-download
```

For development: `pip install -e ".[dev]"` (pytest, ruff).

## Quick start (demo video)

[`example/demo.mp4`](example/demo.mp4) is a public clip (15–60 s excerpt from local training footage 0612, ~45 s, with audio).

```bash
# Recommended: person∩ball with fixed ball threshold (default 0.7; tuned for demo)
volleyball-clip both \
  --input example/demo.mp4 \
  --output output/clipped_both.mp4 \
  --person-detect-stride 5

# For other footage, try auto ball threshold
volleyball-clip both \
  --input example/demo.mp4 \
  --output output/clipped_both.mp4 \
  --auto-threshold \
  --person-detect-stride 5

# Person-only / ball-only
volleyball-clip person --input example/demo.mp4 --output output/clipped.mp4 --detect-stride 5
volleyball-clip ball --input example/demo.mp4 --output output/clipped_ball.mp4
```

Manual ball threshold: `--threshold 0.7` (default in [`src/defaults.py`](src/defaults.py)). Omit when using `--auto-threshold`.

## Repository layout

| Path | Description |
|------|-------------|
| `src/` | Python source |
| `src/cli.py` | Unified entry: `volleyball-clip person\|ball\|both` |
| `src/main_both.py` | Person∩ball intersection export |
| `models/` | Default ONNX ball model ([details](models/README.md)) |
| `example/demo.mp4` | Public demo clip from `0612.mp4` (15–60 s, ~45 s, with audio) |
| `scripts/download_assets.py` | Ensure demo + model files exist |
| `output/` | Generated artifacts (gitignored) |

## CLI reference

### Both pipeline (`main_both.py` / `volleyball-clip-both`)

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | required | Input video path |
| `--output` | `output/clipped_both.mp4` | Output video path |
| `--auto-threshold` | false | Auto-select ball heatmap threshold |
| `--target-raw-ratio` | `0.12` | Target raw ball hit ratio for auto mode |
| `--threshold` | `0.7` | Manual ball threshold (omit when using `--auto-threshold`) |
| `--person-conf` | `0.35` | Person detection confidence |
| `--person-detect-stride` | `1` | YOLO stride (use `5` on CPU) |
| `--ball-detect-stride` | `1` | Ball ONNX stride |
| `--person-padding` / `--ball-padding` | `15` | Padding per mask |
| `--person-min-keep-frames` | `30` | Min segment length (person side) |
| `--ball-min-keep-frames` | `50` | Min segment length (ball side) |
| `--on-screen-margin` | `0` | Minimum inset from frame edges (pixels) |
| `--person-cache` / `--ball-cache` | — | Mask cache paths |
| `--preview` / `--no-export` | — | Preview JSON / skip video export |

### Person pipeline (`main.py` / `volleyball-clip-person`)

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | required | Input video path |
| `--padding` | `15` | Frames kept before/after person frames |
| `--conf` | `0.35` | Person detection confidence |
| `--detect-stride` | `1` | Run YOLO every N frames |
| `--min-keep-frames` | `30` | Minimum segment length |
| `--cache` | — | Detection mask cache (`.npy`) |
| `--preview` / `--no-export` | — | Preview JSON / skip video export |

### Ball pipeline (`main_ball.py` / `volleyball-clip-ball`)

| Option | Default | Description |
|--------|---------|-------------|
| `--input` | required | Input video path |
| `--threshold` | `0.7` | Heatmap binarization threshold |
| `--auto-threshold` | false | Auto threshold (same as both) |
| `--target-raw-ratio` | `0.12` | Target raw ball hit ratio for auto mode |
| `--padding` | `15` | Frames kept before/after ball frames |
| `--detect-stride` | `1` | Run ball ONNX every N frames |
| `--on-screen-margin` | `0` | Minimum inset from frame edges (pixels) |
| `--min-keep-frames` | `50` | Minimum segment length |
| `--cache` | — | Detection mask cache (`.npy`) |
| `--debug-dir` | — | CSV + timeline PNG |

## Tuning tips

**Both**: segments too short → increase `--person-padding` / `--ball-padding` or `--person-min-keep-frames` / `--ball-min-keep-frames`; pick-up footage remains → use `--auto-threshold` or raise `--threshold`

**Person**: cuts too aggressively → lower `--conf`; slow on CPU → `--detect-stride 5`

**Ball**: cuts too aggressively → lower `--threshold`; pick-up segments remain → raise `--threshold` (default 0.7) or use `--auto-threshold`

## Evaluating results

After a run, check:

1. **Terminal stats** — kept duration vs source, segment count (`both` example: `Intersect: 9.4s / 45.0s, 2 segments`)
2. **`segments.json`** — written next to the output mp4 automatically in **`both`** mode; for `person` / `ball`, pass `--preview` to write JSON to a chosen path
3. **Playback** — compare `example/demo.mp4` with the output file

Preview without exporting:

```bash
volleyball-clip both --input example/demo.mp4 --preview output/preview.json --no-export --person-detect-stride 5
```

## Local debugging

The public repository ships only `example/demo.mp4`. Full training footage (e.g. `0612.mp4`) is gitignored; place your own files under `example/` for longer runs.

```bash
# Compare person / sequential / ball pipelines (demo or local footage)
python src/compare_pipelines.py --input example/demo.mp4 --output-dir output/compare

# Auto-threshold demo (default demo video)
python src/run_auto_demo.py --videos demo

# Threshold sweep
python src/sweep_threshold.py --input example/demo.mp4 --output-dir output/threshold_sweep
```

## FAQ

**Missing model or demo.mp4**

Run `python scripts/download_assets.py`, or download assets from [GitHub Releases](https://github.com/YUFei-JI-1/volleyball_clip/releases).

**FFmpeg error: `hvc1 unknown codec`**

Install a recent FFmpeg (Gyan on Windows) or pass `--ffmpeg` explicitly.

**Cache seems ignored**

Caches are validated against frame count and metadata. Use a new `--cache` path (or `--person-cache` / `--ball-cache` in `both` mode) after changing the video or detection settings.

**First YOLO run downloads `yolov8n.pt`**

Ultralytics downloads weights on first use. They are not stored in this repository.

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -q
ruff check src tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

This repository's own source code is distributed under the **[GNU Affero General Public License v3.0](LICENSE)**.

### How that applies here

- The person-detection part depends on **[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)**, whose GitHub repository is published under **AGPL-3.0** and also references a separate enterprise/commercial licensing path.
- Parts of the ball-detection implementation were adapted from **[fast-volleyball-tracking-inference](https://github.com/asigatchov/fast-volleyball-tracking-inference)**, whose GitHub repository is published under **MIT**.
- This repository therefore keeps the project itself under **AGPL-3.0**, while preserving attribution and the upstream MIT notice for the adapted ball-tracking material.

### Important distinction

The AGPL-3.0 license in this repository applies to this repository as a whole, but it does **not** erase the original MIT permission notice for upstream material adapted from `fast-volleyball-tracking-inference`.

### Third-party components

| Component | Public upstream license | Notes |
|-----------|-------------------------|-------|
| This repository's original code | AGPL-3.0 | See [LICENSE](LICENSE) |
| Ultralytics YOLO / `ultralytics` | AGPL-3.0 | Upstream repository license |
| `yolov8n.pt` | Ultralytics distribution terms | Downloaded by Ultralytics on first use; not stored in this repo |
| `fast-volleyball-tracking-inference` | MIT | Adapted code and bundled model attribution preserved in [NOTICE](NOTICE) |
| Bundled VballNet ONNX files from that upstream line | MIT, based on the upstream repository-level license visible on GitHub as of July 4, 2026 | No separate model-specific license file was present in the upstream repository at review time |
| ONNX Runtime | MIT | Python dependency |
| FFmpeg | LGPL/GPL depending on build | External binary, not part of this repository |

See [NOTICE](NOTICE) and [models/README.md](models/README.md) for attribution details and the scope of the bundled model files.

## Acknowledgments

We gratefully acknowledge:

- **[asigatchov / fast-volleyball-tracking-inference](https://github.com/asigatchov/fast-volleyball-tracking-inference)** — MIT; ball detection code adapted from this project
- **[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)** — YOLOv8n person detection (AGPL-3.0)
- **[FFmpeg](https://ffmpeg.org/)** — segment extraction and concatenation
- **[ONNX Runtime](https://onnxruntime.ai/)** — ONNX inference

## Roadmap

- Batch processing for folders of videos (`--input-dir`)
- HTML timeline visualization from preview JSON
