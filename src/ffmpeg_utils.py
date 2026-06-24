"""Locate and validate FFmpeg on Windows (avoids stale PATH entries)."""

import os
import re
import shutil
import subprocess
from pathlib import Path


def _run_version(ffmpeg_path: str) -> str:
    result = subprocess.run(
        [ffmpeg_path, "-version"],
        capture_output=True,
        text=True,
    )
    return (result.stdout or "") + (result.stderr or "")


def _score_ffmpeg(version_text: str) -> int:
    """Higher score = prefer this binary."""
    score = 0
    built = re.search(r"built on \w+ \d+ (\d{4})", version_text)
    if built:
        year = int(built.group(1))
        if year >= 2018:
            score += year
        elif year < 2015:
            score -= 1000
    major = re.search(r"ffmpeg version (\d+)", version_text)
    if major:
        score += int(major.group(1)) * 10
    if "full_build" in version_text or "gyan.dev" in version_text.lower():
        score += 50
    return score


def _candidate_paths() -> list[Path]:
    candidates: list[Path] = []
    env_bin = os.environ.get("FFMPEG_BINARY")
    if env_bin:
        candidates.append(Path(env_bin))

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_pkgs = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_pkgs.is_dir():
            for pkg_dir in winget_pkgs.glob("Gyan.FFmpeg*"):
                for exe in pkg_dir.glob("**/bin/ffmpeg.exe"):
                    candidates.append(exe)

    candidates.append(Path("C:/ffmpeg/bin/ffmpeg.exe"))

    which = shutil.which("ffmpeg")
    if which:
        candidates.append(Path(which))

    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def resolve_ffmpeg(explicit: str | None = None) -> str:
    """Return path to the best available ffmpeg executable."""
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"FFmpeg not found at: {explicit}")
        return str(path.resolve())

    best_path: str | None = None
    best_score = -1
    for candidate in _candidate_paths():
        if not candidate.is_file():
            continue
        version_text = _run_version(str(candidate))
        score = _score_ffmpeg(version_text)
        if score > best_score:
            best_score = score
            best_path = str(candidate.resolve())

    if best_path is None:
        raise RuntimeError(
            "FFmpeg not found. Install FFmpeg (e.g. winget install Gyan.FFmpeg) "
            "or pass --ffmpeg PATH."
        )
    return best_path


def probe_video_decode(ffmpeg_path: str, input_path: str) -> bool:
    """Check whether ffmpeg can decode the input video stream."""
    result = subprocess.run(
        [
            ffmpeg_path,
            "-hide_banner",
            "-loglevel", "error",
            "-i", input_path,
            "-an",
            "-t", "0.1",
            "-f", "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def describe_ffmpeg(ffmpeg_path: str) -> str:
    text = _run_version(ffmpeg_path)
    first_line = text.splitlines()[0] if text else ffmpeg_path
    return f"{first_line} ({ffmpeg_path})"
