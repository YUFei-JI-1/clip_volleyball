from unittest.mock import patch

from ffmpeg_utils import _score_ffmpeg


def test_score_ffmpeg_prefers_recent_build():
    old = "ffmpeg version N-55702 built on Aug 21 2013"
    new = "ffmpeg version 8.1.1-full_build-www.gyan.dev Copyright (c) 2000-2026"
    assert _score_ffmpeg(new) > _score_ffmpeg(old)


def test_resolve_ffmpeg_uses_explicit_path(tmp_path):
    fake = tmp_path / "ffmpeg.exe"
    fake.write_text("stub")

    with patch("ffmpeg_utils._run_version", return_value="ffmpeg version 8.1.1"):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value.returncode = 0
            from ffmpeg_utils import resolve_ffmpeg

            path = resolve_ffmpeg(str(fake))
            assert path == str(fake.resolve())
