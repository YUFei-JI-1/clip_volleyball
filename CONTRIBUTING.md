# Contributing to Volleyball Clip

Thank you for your interest in contributing.

## Development setup

```bash
git clone https://github.com/YUFei-JI-1/volleyball_clip.git
cd volleyball_clip
pip install -e ".[dev]"
python scripts/download_assets.py --no-download
pytest tests/ -q
ruff check src tests
```

## Project layout

| Area | Location |
|------|----------|
| Unified CLI | `src/cli.py` |
| Person / ball / both entry points | `src/main.py`, `src/main_ball.py`, `src/main_both.py` |
| Shared clip pipeline | `src/pipeline.py`, `src/segments.py`, `src/exporter.py` |
| Person∩ball intersection | `src/intersect.py` |
| Ball auto-threshold | `src/auto_threshold.py`, `src/ball_pipeline.py` |
| Defaults & paths | `src/defaults.py`, `src/paths.py` |
| Tuning / batch tools | `src/compare_pipelines.py`, `src/sweep_threshold.py`, etc. |

## Guidelines

1. **Keep changes focused** — one logical change per pull request.
2. **Match existing style** — run `ruff check src tests --fix` before submitting.
3. **Add tests** for new logic in `tests/` when behavior is non-trivial.
4. **Do not commit** large private training videos; use `example/demo.mp4` for demos.
5. **License awareness** — project source is AGPL-3.0; upstream YOLO and ball-tracking code have separate licenses (see [NOTICE](NOTICE)).

## Pull requests

1. Fork and create a feature branch from `main`.
2. Ensure `pytest` and `ruff` pass.
3. Update [CHANGELOG.md](CHANGELOG.md) under `Unreleased` for user-visible changes.
4. Describe the pipeline mode affected (`person`, `ball`, or `both`) and include sample commands if CLI changes.

## Reporting issues

Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md). Include:

- OS, Python version, FFmpeg version
- Full command line and relevant flags (`--auto-threshold`, stride, etc.)
- Whether the issue is in `person`, `ball`, or `both` mode

## Releases

Maintainers tag releases as `v0.x.y` and attach:

- `VballNetV1c_seq9_grayscale_best.onnx`
- `demo.mp4` (optional if already in repo)

Update `RELEASE_TAG` in `scripts/download_assets.py` when publishing.
