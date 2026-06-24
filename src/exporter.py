"""FFmpeg-based segment extraction and concatenation."""

import subprocess
import tempfile
from pathlib import Path

from tqdm import tqdm

from ffmpeg_utils import describe_ffmpeg, probe_video_decode, resolve_ffmpeg
from opencv_exporter import export_segments_opencv


def export_segments(
    input_path: str,
    output_path: str,
    segments: list[tuple[int, int]],
    fps: float,
    ffmpeg_path: str | None = None,
    no_audio: bool = False,
    opencv_fallback: bool = True,
) -> None:
    """Extract frame segments and concatenate into a single output video."""
    if not segments:
        raise ValueError("No segments to export")

    ffmpeg = resolve_ffmpeg(ffmpeg_path)
    print(f"Using FFmpeg: {describe_ffmpeg(ffmpeg)}")

    if not probe_video_decode(ffmpeg, input_path):
        if opencv_fallback:
            print(
                "Warning: FFmpeg cannot decode this video (likely HEVC on an old binary). "
                "Falling back to OpenCV export (video only, no audio)."
            )
            export_segments_opencv(input_path, output_path, segments, fps)
            return
        raise RuntimeError(
            f"FFmpeg cannot decode {input_path}. "
            "Install a full FFmpeg build (winget install Gyan.FFmpeg) "
            "or pass --ffmpeg PATH, or use --opencv-only."
        )

    output_path = str(Path(output_path))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="volleyball_clip_") as tmp_dir:
        segment_files: list[str] = []
        for i, (start, end) in enumerate(
            tqdm(segments, desc="Extracting segments", unit="seg")
        ):
            start_sec = start / fps
            duration_sec = (end - start + 1) / fps
            seg_path = str(Path(tmp_dir) / f"seg_{i:04d}.mp4")
            _extract_segment(
                ffmpeg, input_path, seg_path, start_sec, duration_sec, no_audio
            )
            segment_files.append(seg_path)

        _concat_segments(ffmpeg, segment_files, output_path)


def _extract_segment(
    ffmpeg: str,
    input_path: str,
    output_path: str,
    start_sec: float,
    duration_sec: float,
    no_audio: bool,
) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-ss", f"{start_sec:.6f}",
        "-i", input_path,
        "-t", f"{duration_sec:.6f}",
        "-map", "0:v:0",
    ]
    if no_audio:
        cmd.append("-an")
    else:
        cmd.extend(["-map", "0:a?"])
        cmd.extend(["-c:a", "aac", "-b:a", "128k"])
    cmd.extend([
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",
        "-avoid_negative_ts", "make_zero",
        output_path,
    ])
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg segment extraction failed:\n{result.stderr}"
        )


def _concat_segments(ffmpeg: str, segment_files: list[str], output_path: str) -> None:
    concat_list = Path(output_path).parent / "_concat_list.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for seg in segment_files:
            escaped = seg.replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-f", "concat",
        "-safe", "0",
        "-i", str(concat_list),
        "-c", "copy",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    concat_list.unlink(missing_ok=True)

    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg concat failed:\n{result.stderr}"
        )
