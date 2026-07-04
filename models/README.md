# Ball tracking models

## Included model

| File | Description |
|------|-------------|
| `VballNetV1c_seq9_grayscale_best.onnx` | Volleyball ball tracker (GRU + seq9), grayscale input 512×288 |

### Technical specs

- **Input**: 9-frame grayscale sequence, resized to **512×288** (width × height)
- **Output**: 9 heatmaps per batch; default CLI threshold **0.7** (see `src/defaults.py`)
- **Filename convention**: must contain `seq3`, `seq9`, or `seq15` for batch size inference
- **GRU state**: models with `h0` / `hn` inputs are supported automatically

### Usage

```bash
python src/main_ball.py --input example/demo.mp4 --model models/VballNetV1c_seq9_grayscale_best.onnx
```

### License and provenance

The default ONNX file in this directory follows the public upstream licensing information that was visible when this repository was reviewed.

- The main upstream reference used for the ball-tracking pipeline is **[fast-volleyball-tracking-inference](https://github.com/asigatchov/fast-volleyball-tracking-inference)**.
- That upstream GitHub repository publicly shows a **repository-level MIT license**.
- At review time, no separate license file was present specifically under the upstream `models/` directory.

For that reason, this repository treats the bundled VballNet ONNX file as distributed under the upstream repository-level **MIT** license, while preserving attribution in the root [NOTICE](../NOTICE) file.

This is distinct from the root **AGPL-3.0** license for this repository's own source code (see [../LICENSE](../LICENSE)).

If the upstream repository later publishes model-specific licensing terms that differ from the repository-level MIT license, those upstream terms should be followed for future redistribution.

If the default ONNX file is missing after clone, run `python scripts/download_assets.py` or download it from [GitHub Releases](https://github.com/YUFei-JI-1/volleyball_clip/releases).

## Adding other models

Place additional `.onnx` files here. The filename should include `seq3`, `seq9`, or `seq15` so the batch size is inferred correctly.
