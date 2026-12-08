"""Run the audit, exploratory analysis, model selection and held-out evaluation."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from dataset import ROOT, clean, load_data

REPORTS = ROOT / "reports"
SEED = 42
LABELS = ["ham", "spam"]


def save_plot(ax, name):
    figure = ax.get_figure()
    figure.tight_layout()
    figure.savefig(REPORTS / name, dpi=150)
    plt.close(figure)


def explore(frame):
    lengths = frame.assign(characters=frame.message.str.len(),
                           words=frame.message.str.split().str.len())
    lengths.groupby("label")[["characters", "words"]].describe().T.to_csv(
        REPORTS / "length_statistics.csv", index_label=["unit", "statistic"])
    ax = sns.countplot(data=frame, x="label", order=LABELS, color="steelblue")
    ax.set(title="Cleaned SMS collection", xlabel="Class", ylabel="Messages")
    save_plot(ax, "class_counts.png")
    ax = sns.ecdfplot(data=lengths, x="characters", hue="label")
    ax.set(title="Message length within each class", xlabel="Characters", ylabel="Cumulative fraction")
    save_plot(ax, "message_lengths.png")


def candidates():
    models = {"Dummy": DummyClassifier(strategy="most_frequent"),
              "MultinomialNB": MultinomialNB(alpha=0.1),
              "LogisticRegression": LogisticRegression(C=4, class_weight="balanced",
                                                       solver="liblinear", random_state=SEED)}
    return {name: Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                            ("classifier", classifier)]) for name, classifier in models.items()}


def masked_excerpt(message):
    # Reveal only common topic words. Names, numbers and contact details stay hidden.
    allowed = {"call", "free", "text", "stop", "claim", "prize", "win", "cash",
               "reply", "urgent", "now", "today", "tomorrow", "home", "meeting"}
    return " ".join(word.lower() if word.lower() in allowed else "[...]" for word in message.split()[:20])


def main():
    REPORTS.mkdir(exist_ok=True)
    raw = load_data()
    frame, audit = clean(raw)
    explore(frame)
    train, test = train_test_split(frame, test_size=0.2, random_state=SEED, stratify=frame.label)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scorer = make_scorer(f1_score, pos_label="spam", zero_division=0)
    models = candidates()
    results = {}
    for name, model in models.items():
        scores = cross_val_score(model, train.message, train.label, cv=cv, scoring=scorer, error_score="raise")
        results[name] = {"folds": scores.tolist(), "mean": float(np.mean(scores)), "std": float(np.std(scores))}
    best = max(results, key=lambda name: results[name]["mean"])
    model = models[best].fit(train.message, train.label)
    predictions = model.predict(test.message)
    matrix = confusion_matrix(test.label, predictions, labels=LABELS)
    ax = sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                     xticklabels=LABELS, yticklabels=LABELS)
    ax.set(title="Held-out SMS predictions", xlabel="Predicted class", ylabel="True class")
    save_plot(ax, "confusion_matrix.png")
    spam_col = list(model.classes_).index("spam")
    errors = test.assign(predicted=predictions, spam_probability=model.predict_proba(test.message)[:, spam_col])
    errors = errors.loc[errors.label.ne(errors.predicted)].copy()
    errors["masked_excerpt"] = errors.message.map(masked_excerpt)
    errors.drop(columns="message").to_csv(REPORTS / "misclassifications.csv", index=False)
    metrics = {"audit": audit, "classes": {k: v.label.value_counts().to_dict() for k, v in
               [("raw", raw), ("clean", frame), ("train", train), ("test", test)]},
               "cv_spam_f1": results, "selected_model": best, "labels": LABELS,
               "confusion_matrix": matrix.tolist(),
               "test": classification_report(test.label, predictions, labels=LABELS, output_dict=True, zero_division=0)}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    target = ROOT / "models" / "spam_pipeline.joblib"
    target.parent.mkdir(exist_ok=True)
    joblib.dump(model, target, compress=3)
    print(f"{best} | CV spam F1 {results[best]['mean']:.4f} | test spam F1 {metrics['test']['spam']['f1-score']:.4f}")


if __name__ == "__main__":
    main()
