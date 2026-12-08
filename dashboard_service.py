"""Read assessment artifacts and run bounded, in-memory inference."""
import csv
import io
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from time import perf_counter

import history
from predict import load_model, validate_message

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
MAX_BYTES = 1024 * 1024
MAX_ROWS = 500


@lru_cache(maxsize=1)
def assessment():
    metrics = json.loads((REPORTS / "metrics.json").read_text(encoding="utf-8"))
    with (REPORTS / "length_statistics.csv").open(encoding="utf-8", newline="") as source:
        lengths = list(csv.DictReader(source))
    groups = defaultdict(list)
    with (REPORTS / "misclassifications.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            groups[row["label"], row["predicted"]].append(float(row["spam_probability"]))
    errors = [{"actual": actual, "predicted": predicted, "count": len(scores),
               "min": min(scores), "max": max(scores)}
              for (actual, predicted), scores in sorted(groups.items())]
    return {**metrics, "lengths": lengths, "errors": errors}


def metadata():
    model = load_model()
    vectorizer = model.named_steps["tfidf"]
    return {"assessment": history.MODEL_VERSION, "classifier": type(model[-1]).__name__,
            "vectorizer": type(vectorizer).__name__, "features": len(vectorizer.vocabulary_),
            "ngram_range": vectorizer.ngram_range, "classes": model.classes_.tolist()}


@lru_cache(maxsize=1)
def feature_names():
    return load_model().named_steps["tfidf"].get_feature_names_out()


def explain(message):
    model = load_model()
    vector = model.named_steps["tfidf"].transform([message])
    classifier = model.named_steps["classifier"]
    sign = 1 if classifier.classes_[1] == "spam" else -1
    weights = classifier.coef_[0] * sign
    terms = [{"term": str(feature_names()[i]), "tfidf": float(value),
              "coefficient": float(weights[i]), "contribution": float(value * weights[i])}
             for i, value in zip(vector.indices, vector.data)]
    terms.sort(key=lambda item: item["contribution"])
    intercept = float(classifier.intercept_[0] * sign)
    return {"intercept": intercept, "matched_features": len(terms),
            "spam_log_odds": intercept + sum(t["contribution"] for t in terms),
            "ham": [t for t in terms if t["contribution"] < 0][:6],
            "spam": [t for t in reversed(terms) if t["contribution"] > 0][:6]}


def classify_csv(data):
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if header.count("message") != 1:
            raise ValueError("Include exactly one column named message.")
        column = header.index("message")
        messages = []
        for index, row in enumerate(reader, start=1):
            if index > MAX_ROWS:
                raise ValueError(f"Upload at most {MAX_ROWS} records.")
            if len(row) != len(header):
                raise ValueError(f"Record {index} has the wrong number of columns.")
            try:
                messages.append(validate_message(row[column]))
            except ValueError as exc:
                raise ValueError(f"Record {index}: {exc}") from exc
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Supply a valid UTF-8 CSV file.") from exc
    if not messages:
        raise ValueError("Include at least one message record.")
    model = load_model()
    start = perf_counter()
    scores = model.predict_proba(messages)
    per_row_ms = (perf_counter() - start) * 1000 / len(messages)
    records = []
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["record", "label", *[f"probability_{label}" for label in model.classes_]])
    for index, values in enumerate(scores, start=1):
        label = str(model.classes_[values.argmax()])
        writer.writerow([index, label, *values])
        probabilities = dict(zip(model.classes_, values))
        records.append((messages[index-1], label, probabilities['ham'], probabilities['spam']))
    history.record(records, 'batch', per_row_ms)
    return output.getvalue()

