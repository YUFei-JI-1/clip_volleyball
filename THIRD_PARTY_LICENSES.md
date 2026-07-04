# Third-Party Licensing Notes

This repository combines original code with references to third-party upstream
projects.

## Ultralytics YOLO

- Upstream: https://github.com/ultralytics/ultralytics
- Public GitHub license at review time: AGPL-3.0
- Role in this project: person detection dependency via the `ultralytics`
  Python package
- Repository status here: not vendored; YOLO weights such as `yolov8n.pt` are
  downloaded by Ultralytics on first use and are not stored in this repository

## fast-volleyball-tracking-inference

- Upstream: https://github.com/asigatchov/fast-volleyball-tracking-inference
- Public GitHub license at review time: MIT
- Role in this project: ball-tracking pipeline inspiration and partial code
  adaptation
- Repository status here: attribution and MIT notice are preserved in
  [NOTICE](NOTICE)

## Bundled VballNet ONNX file

- File in this repository: `models/VballNetV1c_seq9_grayscale_best.onnx`
- Provenance basis used by this repository: the upstream
  `fast-volleyball-tracking-inference` GitHub repository publicly distributed
  ONNX model files from its `models/` directory under a repository-level MIT
  license when reviewed on July 4, 2026
- Caution: no separate model-specific license file was visible in that
  upstream `models/` directory at review time; if upstream later publishes
  model-specific terms, those should be followed for future redistribution
