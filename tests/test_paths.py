"""Tests for resource path resolution."""

from paths import default_model_path, project_root, resource_path


def test_project_root_points_to_repo():
    root = project_root()
    assert (root / "src").is_dir()
    assert (root / "pyproject.toml").is_file()


def test_resource_path_joins_under_root():
    assert resource_path("models/foo.onnx") == project_root() / "models" / "foo.onnx"


def test_default_model_path():
    assert default_model_path().name == "VballNetV1c_seq9_grayscale_best.onnx"


def test_volleyball_clip_home_override(tmp_path, monkeypatch):
    fake = tmp_path / "fake_home"
    fake.mkdir()
    monkeypatch.setenv("VOLLEYBALL_CLIP_HOME", str(fake))
    assert project_root() == fake.resolve()
