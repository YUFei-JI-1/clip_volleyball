# Volleyball Clip

![Demo](docs/demo.gif)

自动剪切排球训练视频：保留**原时间轴上同时有人且有球**的片段，或分别按人 / 按球剪切，拼接为单一视频（音画同步）。

[English README](README.en.md)

## 功能

- **人∩球（推荐）**：原片上同时满足「至少一人」且「球在画面内」的片段
- **按人剪切**：去掉长时间无人帧
- **按球剪切**：去掉球已飞出画面、但球员仍在场内的片段
- **自动阈值**：球检测可 `--auto-threshold`，一次 ONNX 推理后自动选阈值
- **预览 JSON**、**检测缓存**、**调试 CSV/时间线图**

```mermaid
flowchart LR
    subgraph both [推荐 人∩球]
        V0[原片] --> YOLO0[YOLOv8n]
        V0 --> ONNX0[VballNet ONNX]
        YOLO0 --> AND[原时间轴交集]
        ONNX0 --> AND
        AND --> OUT0[clipped_both.mp4]
    end
    subgraph person [可选 仅人]
        V1[视频] --> YOLO[YOLOv8n]
        YOLO --> OUT1[clipped.mp4]
    end
    subgraph ball [可选 仅球]
        V2[视频] --> ONNX[VballNet ONNX]
        ONNX --> OUT2[clipped_ball.mp4]
    end
```

## 三种模式对比

| 模式 | 命令 | 语义 |
|------|------|------|
| **both**（默认推荐） | `volleyball-clip both` | 原时间轴：人 mask 与球 mask 各自 padding 后 **AND** |
| person | `volleyball-clip person` | 仅保留检测到人的片段 |
| ball | `volleyball-clip ball` | 仅保留球在画面内的片段 |
| 顺序剪（备选） | 先 `person` 再对输出 `ball` | 在**压缩后**的时间轴上二次剪切，与 both **不等价** |

## 环境要求

- Python 3.9+
- FFmpeg（推荐 Gyan 完整版，支持 HEVC/H.265）

| 平台 | FFmpeg |
|------|--------|
| Windows | `winget install Gyan.FFmpeg` |
| macOS | `brew install ffmpeg` |
| Linux | `sudo apt install ffmpeg` |

程序会自动查找 winget 安装的 Gyan FFmpeg，**无需**手动改 PATH。

## 安装

1. **Python 3.9+**
2. **克隆并安装依赖**

```bash
git clone https://github.com/YUFei-JI-1/volleyball_clip.git
cd volleyball_clip
pip install -r requirements.txt
```

3. **安装 FFmpeg**（见上表；Windows 推荐 Gyan 版）
4. **安装本项目 CLI**

```bash
pip install -e .
```

5. **确认资源**（模型 + demo；通常 clone 后已包含）

```bash
python scripts/download_assets.py --no-download
```

开发环境额外安装：`pip install -e ".[dev]"`（含 pytest、ruff）。

## 快速开始（演示视频）

[`example/demo.mp4`](example/demo.mp4) 为公开演示片段（自本地训练片 0612 的 15–60s，约 45s，含音轨）。

```bash
# 推荐：人∩球 + 固定球阈值（默认 0.7，demo 已调优）
volleyball-clip both \
  --input example/demo.mp4 \
  --output output/clipped_both.mp4 \
  --person-detect-stride 5

# 其他素材可尝试自动球阈值
volleyball-clip both \
  --input example/demo.mp4 \
  --output output/clipped_both.mp4 \
  --auto-threshold \
  --person-detect-stride 5

# 仅人 / 仅球
volleyball-clip person --input example/demo.mp4 --output output/clipped.mp4 --detect-stride 5
volleyball-clip ball --input example/demo.mp4 --output output/clipped_ball.mp4
```

手动指定球阈值：`--threshold 0.7`（默认值，见 [`src/defaults.py`](src/defaults.py)）。使用 `--auto-threshold` 时可省略 `--threshold`。

## 仓库结构

| 路径 | 说明 |
|------|------|
| `src/` | Python 源码 |
| `src/cli.py` | 统一入口 `volleyball-clip person\|ball\|both` |
| `models/` | ONNX 球检测模型（见 [models/README.md](models/README.md)） |
| `example/demo.mp4` | 公开演示片段（0612 的 15–60s，约 45s，含音轨） |
| `scripts/download_assets.py` | 补齐 demo / 模型 |
| `output/` | 运行输出（已被 `.gitignore` 忽略） |

## 常用参数

### `both` / `volleyball-clip-both`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | （必填） | 输入视频 |
| `--output` | `output/clipped_both.mp4` | 输出路径 |
| `--auto-threshold` | false | 自动选择球热力图阈值 |
| `--target-raw-ratio` | 0.12 | 自动阈值目标：约 12% 原始帧有球 |
| `--threshold` | 0.7 | 手动球阈值（与 `--auto-threshold` 二选一） |
| `--person-conf` | 0.35 | 人体检测置信度 |
| `--person-detect-stride` | 1 | 人体检测 stride（CPU 建议 5） |
| `--ball-detect-stride` | 1 | 球检测 stride |
| `--person-padding` / `--ball-padding` | 15 | 各自 padding |
| `--person-min-keep-frames` | 30 | 人侧最短片段 |
| `--ball-min-keep-frames` | 50 | 球侧最短片段 |
| `--on-screen-margin` | 0 | 球距画面边缘最小像素 |
| `--person-cache` / `--ball-cache` | - | 掩码缓存 `.npy` |
| `--preview` / `--no-export` | - | 预览 JSON / 不导出视频 |

### `person` / `volleyball-clip-person`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | （必填） | 输入视频 |
| `--padding` | 15 | 含人帧前后保留帧数 |
| `--conf` | 0.35 | 人体检测置信度 |
| `--detect-stride` | 1 | 每 N 帧检测一次 |
| `--min-keep-frames` | 30 | 最短片段帧数 |
| `--cache` | - | 检测掩码缓存 `.npy` |
| `--preview` / `--no-export` | - | 预览 JSON / 不导出视频 |

### `ball` / `volleyball-clip-ball`

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | （必填） | 输入视频 |
| `--threshold` | 0.7 | 球热力图阈值 |
| `--auto-threshold` | false | 自动阈值（见 both） |
| `--target-raw-ratio` | 0.12 | 自动阈值目标原始帧有球比例 |
| `--padding` | 15 | 含球帧前后保留帧数 |
| `--detect-stride` | 1 | 每 N 帧运行一次 ONNX |
| `--on-screen-margin` | 0 | 球距边缘最小像素 |
| `--min-keep-frames` | 50 | 最短片段帧数 |
| `--cache` | - | 检测掩码缓存 `.npy` |
| `--debug-dir` | - | `ball_frames.csv` + 时间线图 |

## 调参建议

**人∩球**：片段太短 → 增大 `--person-padding` / `--ball-padding` 或 `--person-min-keep-frames` / `--ball-min-keep-frames`；仍留捡球段 → 使用 `--auto-threshold` 或提高 `--threshold`

**按人**：剪太多 → 降 `--conf`；CPU 慢 → `--detect-stride 5`

**按球**：剪太多 → 降 `--threshold`；仍留捡球段 → 提高 `--threshold`（默认 0.7）或使用 `--auto-threshold`

## 效果评估

运行后检查：

1. **终端输出**：保留时长 / 原片时长、段数（`both` 模式示例：`Intersect: 9.4s / 45.0s, 2 segments`）
2. **`segments.json`**：`both` 模式导出时自动写入输出 mp4 同目录；`person` / `ball` 需用 `--preview` 指定 JSON 路径
3. **播放对比**：原片 `example/demo.mp4` 与输出 mp4 对照，确认已去掉无人或捡球段

预览模式（不导出视频）：

```bash
volleyball-clip both --input example/demo.mp4 --preview output/preview.json --no-export --person-detect-stride 5
```

## 本地调试

公开仓库仅含 `example/demo.mp4`。本地完整训练片（如 `0612.mp4`）已在 `.gitignore`，可自行放入 `example/` 做长片调参。

```bash
# 管线 A/B/C 对比（demo 或本地长片均可）
python src/compare_pipelines.py --input example/demo.mp4 --output-dir output/compare

# 自动阈值 demo（默认 demo 视频）
python src/run_auto_demo.py --videos demo

# 多阈值扫描
python src/sweep_threshold.py --input example/demo.mp4 --output-dir output/threshold_sweep
```

## 常见问题

**缺少模型或 demo.mp4**

运行 `python scripts/download_assets.py`，或从 [GitHub Releases](https://github.com/YUFei-JI-1/volleyball_clip/releases) 下载 `VballNetV1c_seq9_grayscale_best.onnx` 与 `demo.mp4`。

**FFmpeg 报错 `hvc1 unknown codec`**

PATH 里仍是旧 FFmpeg；程序会优先 Gyan 版，也可 `--ffmpeg` 指定完整路径。

**缓存似乎未生效**

缓存会校验帧数与元数据。更换视频或检测参数后，请使用新的 `--cache`（或 `--person-cache` / `--ball-cache`）路径。

**首次运行 YOLO**

Ultralytics 会在首次人体检测时自动下载 `yolov8n.pt`（不在本仓库内）。

## 许可与致谢

本仓库**自行编写的源码**采用 **[GNU Affero General Public License v3.0](LICENSE)** 发布。

### 这里的许可证关系

- 人体检测部分依赖 **[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)**；其 GitHub 仓库当前公开标注为 **AGPL-3.0**，并提供单独的企业/商业授权路径。
- 球检测实现中的部分代码改写自 **[fast-volleyball-tracking-inference](https://github.com/asigatchov/fast-volleyball-tracking-inference)**；其 GitHub 仓库当前公开标注为 **MIT**。
- 因此，本仓库整体继续以 **AGPL-3.0** 发布，同时保留上述 MIT 上游材料所要求的归属与许可说明。

### 一个重要区分

本仓库采用 AGPL-3.0，**并不意味着**来自 `fast-volleyball-tracking-inference` 的上游 MIT 许可声明会被抹除；对改写部分仍需保留原始 MIT 归属与许可文本。

### 第三方组件

| 组件 | 上游公开许可证 | 说明 |
|------|----------------|------|
| 本仓库原创代码 | AGPL-3.0 | 见 [LICENSE](LICENSE) |
| Ultralytics YOLO / `ultralytics` | AGPL-3.0 | 上游仓库许可证 |
| `yolov8n.pt` | Ultralytics 分发条款 | 首次运行由 Ultralytics 自动下载；本仓库不附带 |
| `fast-volleyball-tracking-inference` | MIT | 改写代码与随附模型归属见 [NOTICE](NOTICE) |
| 本仓库随附的 VballNet ONNX 文件 | 基于上游仓库级 MIT 许可证判断为 MIT（按 2026 年 7 月 4 日 GitHub 公示状态） | 复核时未见上游单独的模型子目录许可证文件 |
| ONNX Runtime | MIT | Python 依赖 |
| FFmpeg | LGPL/GPL（视构建而定） | 外部二进制，不属于本仓库源码 |

更具体的归属与模型说明见 [NOTICE](NOTICE) 与 [models/README.md](models/README.md)。

## 开发

```bash
pip install -e ".[dev]"
pytest tests/ -q
ruff check src tests
```

详见 [CONTRIBUTING.md](CONTRIBUTING.md)、[CHANGELOG.md](CHANGELOG.md)。

## 路线图

- 批量处理文件夹（`--input-dir`）
- 从 preview JSON 生成交互式 HTML 时间轴
