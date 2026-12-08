import csv
import io
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

import history
from predict import recorded_prediction

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_storage_summary_filters_export_and_clear():
    sensitive = "Alice 555-0123 alice@example.org call today"
    result = client.post("/predict", json={"message": sensitive}).json()
    batch = client.post("/batch", content="message\nfree prize now\nmeeting tomorrow",
                        headers={"Content-Type": "text/csv"})
    assert batch.is_success
    assert client.post("/explain", json={"message": sensitive}).is_success
    all_rows = client.get("/history").json()
    assert all_rows["matched"] == all_rows["total"] == 3
    assert all_rows["spam"] + all_rows["ham"] == 3
    assert all_rows["spam_rate"] == all_rows["spam"]/3
    assert [r["source"] for r in all_rows["items"]] == ["batch", "batch", "individual"]
    entry = all_rows["items"][-1]
    assert entry["masked_message"] == "[...] [...] [...] call today"
    assert entry["label"] == result["label"]
    assert entry["probability_ham"] == result["probabilities"]["ham"]
    assert entry["probability_spam"] == result["probabilities"]["spam"]
    assert entry["model_version"] == client.get("/model").json()["assessment"]
    assert entry["inference_ms"] >= 0
    assert datetime.fromisoformat(entry["timestamp"]).tzinfo == timezone.utc
    date = entry["timestamp"][:10]
    params = dict(q="CALL", label=entry["label"], start=date, end=date)
    assert client.get("/history", params=params).json()["matched"] == 1
    for query in [dict(q="Alice"), dict(q="' OR 1=1 --"), dict(end="2000-01-01")]:
        assert client.get("/history", params=query).json()["matched"] == 0
    assert client.get("/history?size=1&page=3").json()["items"] == [entry]
    export = client.get("/history/export", params=params)
    rows = list(csv.DictReader(io.StringIO(export.text)))
    assert len(rows) == 1 and rows[0]["masked_message"] == entry["masked_message"]
    assert export.headers["cache-control"] == "no-store"
    assert b"Alice" not in Path(os.environ["SMS_HISTORY_DB"]).read_bytes()
    assert client.delete("/history").status_code == 422
    assert client.request("DELETE", "/history", json={"confirm":False}).status_code == 422
    assert client.request("DELETE", "/history", json={"confirm":True}).json() == {"deleted":3}
    assert client.get("/history").json()["total"] == 0


def test_disabled_recording(monkeypatch):
    monkeypatch.setenv("SMS_HISTORY_ENABLED", "0")
    assert client.post("/predict", json={"message":"meeting today"}).is_success
    assert client.post("/batch", content="message\nfree prize", headers={"Content-Type":"text/csv"}).is_success
    assert not Path(os.environ["SMS_HISTORY_DB"]).exists()
    assert client.get("/history").json()["enabled"] is False


def test_failed_batch_is_atomic():
    with pytest.raises(sqlite3.IntegrityError):
        history.record([("call", "ham", 1, 0), ("free", "invalid", 0, 1)], "batch", 1)
    assert client.post("/batch", content="message\nfree prize\n ", headers={"Content-Type":"text/csv"}).status_code == 422
    assert client.get("/history").json()["total"] == 0


def test_cli_source_and_filter_validation():
    recorded_prediction("call today", "cli")
    assert client.get("/history").json()["items"][0]["source"] == "cli"
    for query in ["page=0", "label=other", "start=bad", "start=2025-01-01&end=2024-01-01"]:
        assert client.get("/history?" + query).status_code == 422
