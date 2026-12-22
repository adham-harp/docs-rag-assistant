from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deps import build_container, get_container
from app.main import app


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {"data_dir": str(tmp_path / "data"), "index_dir": str(tmp_path / "index")}
    return Settings(_env_file=None, **(values | overrides))


@pytest.fixture
def data_dir(tmp_path) -> Path:
    path = tmp_path / "data"
    path.mkdir()
    (path / "venv.md").write_text(
        "# Virtual environments\n\n"
        "Create a virtual environment with python -m venv .venv. Activate it before use.\n",
        encoding="utf-8",
    )
    (path / "bread.txt").write_text("Bread needs flour, water and yeast.\n", encoding="utf-8")
    (path / "image.png").write_bytes(b"\x89PNG")
    return path


@pytest.fixture
def use_container():
    """Install a container built from the given settings and return a client for it."""

    def install(settings: Settings):
        container = build_container(settings)
        app.dependency_overrides[get_container] = lambda: container
        return TestClient(app, base_url="http://localhost"), container

    yield install
    app.dependency_overrides.clear()


@pytest.fixture
def client(tmp_path, data_dir, use_container) -> TestClient:
    return use_container(make_settings(tmp_path))[0]
