import json
import subprocess
import sys

import joblib
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from dataset import ROOT, clean, load_data
from predict import MODEL, predict
from train import LABELS, REPORTS, SEED, masked_excerpt


def test_cleaning():
    raw = pd.DataFrame([
        ("ham", " I am here "), ("ham", "i AM   here"), ("ham", "same"),
        ("spam", "Same"), ("spam", None), (None, "hi")], columns=["label", "message"])
    frame, audit = clean(raw)
    assert frame.message.tolist() == ["I am here"]
    assert audit == dict(raw_rows=6, missing_labels=1, missing_messages=1,
                         repeated_message_rows=2, conflicting_messages=1,
                         conflicting_rows=2, clean_rows=1)


def test_saved_evaluation():
    raw = load_data()
    frame, audit = clean(raw)
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    assert audit == metrics["audit"]
    train, test = train_test_split(frame, test_size=0.2, stratify=frame.label, random_state=SEED)
    assert set(train.message).isdisjoint(test.message)
    scores = metrics["cv_spam_f1"]
    assert all(len(result["folds"]) == 5 for result in scores.values())
    model = joblib.load(MODEL)
    assert type(model.named_steps["classifier"]).__name__ == max(scores, key=lambda k: scores[k]["mean"])
    matrix = confusion_matrix(test.label, model.predict(test.message), labels=LABELS)
    assert matrix.tolist() == metrics["confusion_matrix"]
    errors = pd.read_csv(REPORTS / "misclassifications.csv")
    assert len(errors) == matrix[0, 1] + matrix[1, 0]


def test_mask():
    assert masked_excerpt("Alice call 0123456789 x@example.org") == "[...] call [...] [...]"


@pytest.mark.parametrize("value", [None, 42, "", "  \n", "x" * 4097])
def test_invalid(value):
    with pytest.raises(ValueError):
        predict(value)


def test_cli():
    message = "Can we meet for lunch today?"
    cmd = [sys.executable, str(ROOT / "predict.py")]
    result = subprocess.run(cmd + [message], capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    assert payload == predict(message)
    scores = payload["probabilities"]
    assert set(scores) == {"ham", "spam"}
    assert all(0 <= score <= 1 for score in scores.values())
    assert sum(scores.values()) == pytest.approx(1)
    assert payload["label"] == max(scores, key=scores.get)
    invalid = subprocess.run(cmd + ["   "], capture_output=True, text=True)
    assert invalid.returncode == 2 and "nonblank" in invalid.stderr
