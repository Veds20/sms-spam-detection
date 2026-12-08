import csv
import io
import json
import logging
from math import exp

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from api import app
from dataset import ROOT
from predict import load_model, predict

client = TestClient(app)


def test_dashboard_and_readiness():
    with TestClient(app) as launched:
        assert launched.get("/health").json() == {"status": "ready"}
        for path in ["/", "/assets/style.css", "/assets/app.js", "/docs"]:
            assert launched.get(path).status_code == 200
        metadata = launched.get("/model").json()
        assert metadata["classifier"] == type(load_model()[-1]).__name__
        assert metadata["features"] == len(load_model()[0].vocabulary_)
        assert metadata["classes"] == ["ham", "spam"]


def test_assessment_aggregates():
    results = client.get("/analytics").json()
    saved = json.loads((ROOT / "reports/metrics.json").read_text())
    assert {key: results[key] for key in saved} == saved
    assert sum(group["count"] for group in results["errors"]) == 16
    assert all(set(group) == {"actual", "predicted", "count", "min", "max"}
               for group in results["errors"])
    assert len(results["lengths"]) == 16


@pytest.mark.parametrize("message", ["free prize call now", "lunch at home today", "🫧"])
def test_local_explanation(message):
    result = client.post("/explain", json={"message": message}).json()
    expected = predict(message)["probabilities"]["spam"]
    assert 1 / (1 + exp(-result["spam_log_odds"])) == pytest.approx(expected)
    model = load_model()
    vector = model[0].transform([message])
    assert result["matched_features"] == vector.nnz
    for label, sign in [("spam", 1), ("ham", -1)]:
        terms = result[label]
        assert len(terms) <= 6
        scores = [t["contribution"] * sign for t in terms]
        assert scores == sorted(scores, reverse=True)
        for term in terms:
            i = model[0].vocabulary_[term["term"]]
            assert term["contribution"] * sign > 0
            assert term["contribution"] == pytest.approx(vector[0, i] * model[-1].coef_[0,i])
    if not vector.nnz:
        assert result["ham"] == result["spam"] == []
        assert result["spam_log_odds"] == result["intercept"]


def batch(content):
    return client.post("/batch", content=content, headers={"Content-Type": "text/csv"})


def test_csv_round_trip():
    messages = ["Free prize now", '=Lunch, "tomorrow"?\nSee you then']
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["unused", "message"])
    writer.writerows([["private field", m] for m in messages])
    response = batch(stream.getvalue().encode("utf-8-sig"))
    assert response.status_code == 200
    assert "attachment" in response.headers["content-disposition"]
    assert response.headers["cache-control"] == "no-store"
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(rows) == len(messages)
    for index, (row, message) in enumerate(zip(rows, messages), 1):
        expected = predict(message)
        assert set(row) == {"record", "label", "probability_ham", "probability_spam"}
        assert row["record"] == str(index) and row["label"] == expected["label"]
        assert float(row["probability_spam"]) == pytest.approx(expected["probabilities"]["spam"])


@pytest.mark.parametrize(("content", "status"), [
    (b"message\n", 422), (b"body\nfoo", 422), (b"message,message\na,b", 422),
    (b"message\n \n", 422), (b"message\n\xff", 422), (b'message\n"open', 422),
    (b"message\na,b", 422), (b"message\n" + b"x"*4097, 422),
    (b"message\n" + b"hello\n"*501, 422), (b"x"*1048577, 413)], ids=["empty", "header", "duplicate", "blank", "encoding", "quoting", "width", "length", "rows", "bytes"])
def test_invalid_batch(content, status):
    assert batch(content).status_code == status


def test_media_type_and_privacy(caplog):
    assert client.post("/batch", json={}).status_code == 415
    message = "private-example-text"
    with caplog.at_level(logging.INFO):
        assert client.post("/predict", json={"message": message}).is_success
        response = client.post("/predict", json={"message": {"content": message}})
        assert response.status_code == 422
        assert message not in response.text
        assert message not in caplog.text


def test_unavailable_model(monkeypatch):
    def missing():
        raise FileNotFoundError("sensitive-path")
    monkeypatch.setattr("api.load_model", missing)
    response = client.get("/health")
    assert response.status_code == 503 and "sensitive-path" not in response.text
