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

### License (model weights)

The ONNX weights shipped in this repository are provided for use with Volleyball Clip.

- **Personal / educational use**: permitted.
- **Commercial use or redistribution**: contact the model author before commercial deployment or republishing the weights separately.
- **Attribution**: if you publish work using this model, credit the Volleyball Clip project and note the VballNet model lineage.

This is separate from the **AGPL-3.0 license** on the project source code (see root [LICENSE](../LICENSE)), which applies because the project integrates Ultralytics YOLO.

If the default ONNX file is missing after clone, run `python scripts/download_assets.py` or download it from [GitHub Releases](https://github.com/YUFei-JI-1/volleyball_clip/releases).

## Adding other models

Place additional `.onnx` files here. The filename should include `seq3`, `seq9`, or `seq15` so the batch size is inferred correctly.
