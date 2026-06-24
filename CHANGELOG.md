# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Changed

- GitHub release polish: `.gitignore` for local training videos, docs synced to demo (0612 15–60s), default ball threshold 0.7, username placeholders replaced

## [0.1.0] - 2026-06-24

### Added

- Unified CLI: `volleyball-clip person | ball | both` (also `volleyball-clip-person`, `-ball`, `-both`)
- **`both` pipeline**: person AND ball intersection on the **original video timeline**
- **`--auto-threshold`** for ball detection (heatmap cache + binary search on target raw hit ratio)
- `scripts/download_assets.py` to ensure `example/demo.mp4` and default ONNX model are present
- `src/paths.py` for resource resolution independent of current working directory
- `src/defaults.py` for shared CLI default parameters
- Unit tests for intersect logic, auto-threshold, and path resolution
- CI lint step (`ruff`)
- [CONTRIBUTING.md](CONTRIBUTING.md) and this changelog

### Changed

- README quick start now recommends `both --auto-threshold` as the primary workflow
- `export_intersect.py`, `run_auto_demo.py`, and ball auto-threshold refactored into shared modules
- `pyproject.toml` registers all runtime modules and console scripts

### Notes

- Sequential person-then-ball clipping remains available but is **not equivalent** to `both`
- Source code is licensed under **AGPL-3.0** (Ultralytics YOLO integration)
- Model weights: see [models/README.md](models/README.md)

[0.1.0]: https://github.com/YUFei-JI-1/volleyball_clip/releases/tag/v0.1.0
