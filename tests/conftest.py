from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def fixed_config(monkeypatch) -> None:
    """Run tests with their own settings instead of the user's config.yml."""
    path = Path(__file__).parent / "config.yml"
    monkeypatch.setattr("invertedpen.config.config.CONFIG_PATH", path)
