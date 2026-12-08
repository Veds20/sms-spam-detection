"""Keep application and subprocess tests away from live prediction history."""
import pytest


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, monkeypatch):
    monkeypatch.setenv("SMS_HISTORY_DB", str(tmp_path / "predictions.db"))
    monkeypatch.setenv("SMS_HISTORY_ENABLED", "1")
