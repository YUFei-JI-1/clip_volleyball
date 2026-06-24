#!/usr/bin/env python3
"""Download demo video and ONNX model if missing from the repository."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "VballNetV1c_seq9_grayscale_best.onnx"
DEMO_NAME = "demo.mp4"

# Update RELEASE_TAG when publishing GitHub releases with attached assets.
RELEASE_TAG = "v0.1.0"
RELEASE_BASE = (
    f"https://github.com/YUFei-JI-1/volleyball_clip/releases/download/{RELEASE_TAG}"
)
ASSET_URLS = {
    MODEL_NAME: f"{RELEASE_BASE}/{MODEL_NAME}",
    DEMO_NAME: f"{RELEASE_BASE}/{DEMO_NAME}",
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    try:
        urllib.request.urlretrieve(url, dest)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download {dest.name} from {url}. "
            "Place the file manually or update RELEASE_TAG / YUFei-JI-1 in this script."
        ) from exc


def ensure_assets(
    *,
    model_only: bool = False,
    demo_only: bool = False,
    force: bool = False,
    try_download: bool = True,
) -> list[Path]:
    """Ensure model and/or demo exist; return paths that were created."""
    created: list[Path] = []
    models_dir = REPO_ROOT / "models"
    example_dir = REPO_ROOT / "example"
    model_path = models_dir / MODEL_NAME
    demo_path = example_dir / DEMO_NAME

    need_model = not demo_only
    need_demo = not model_only

    if need_model and (force or not model_path.exists()):
        alt = sorted(models_dir.glob("VballNet*.onnx"))
        if alt and not force:
            if model_path.name != alt[0].name:
                print(f"Using existing model: {alt[0]}")
                if not model_path.exists():
                    shutil.copy2(alt[0], model_path)
                    created.append(model_path)
        elif try_download:
            _download(ASSET_URLS[MODEL_NAME], model_path)
            created.append(model_path)
        else:
            raise FileNotFoundError(f"Missing model: {model_path}")

    if need_demo and (force or not demo_path.exists()):
        source = REPO_ROOT / "example" / "0612.mp4"
        if source.exists():
            print(f"Creating demo from {source} (15s–60s)")
            import subprocess

            from ffmpeg_utils import resolve_ffmpeg

            ffmpeg = resolve_ffmpeg()
            example_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    ffmpeg, "-y", "-ss", "15", "-i", str(source),
                    "-t", "45", "-c:v", "libx264", "-preset", "fast",
                    "-crf", "23", "-c:a", "aac", "-b:a", "128k",
                    str(demo_path),
                ],
                check=True,
            )
            created.append(demo_path)
        elif try_download:
            _download(ASSET_URLS[DEMO_NAME], demo_path)
            created.append(demo_path)
        else:
            raise FileNotFoundError(f"Missing demo: {demo_path}")

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Ensure demo.mp4 and ONNX model exist.")
    parser.add_argument("--model-only", action="store_true")
    parser.add_argument("--demo-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not fetch from GitHub; only copy locally or fail",
    )
    args = parser.parse_args()

    try:
        created = ensure_assets(
            model_only=args.model_only,
            demo_only=args.demo_only,
            force=args.force,
            try_download=not args.no_download,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if created:
        print("Created:")
        for path in created:
            print(f"  {path}")
    else:
        print("All assets present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
