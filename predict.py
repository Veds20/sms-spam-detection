"""Predict one SMS using the locally trained pipeline."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import joblib

MODEL = Path(__file__).resolve().parent / "models" / "spam_pipeline.joblib"
MAX_LENGTH = 4096


def validate_message(message):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Supply a nonblank SMS string.")
    if len(message) > MAX_LENGTH:
        raise ValueError(f"SMS exceeds {MAX_LENGTH} characters.")
    return message.strip()


@lru_cache(maxsize=1)
def load_model():
    if not MODEL.is_file():
        raise FileNotFoundError("Missing model. Run python train.py first.")
    return joblib.load(MODEL)


def predict(message):
    text = validate_message(message)
    model = load_model()
    values = model.predict_proba([text])[0]
    return {"label": str(model.classes_[values.argmax()]),
            "probabilities": dict(zip(model.classes_, map(float, values)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("message", help="One quoted SMS")
    args = parser.parse_args()
    try:
        result = predict(args.message)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
