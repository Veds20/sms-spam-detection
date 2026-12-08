"""Local SQLite prediction history. Only allowlisted excerpt tokens reach storage."""
import csv
import io
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

MODEL_VERSION = "v1.0.0-assessment"
DEFAULT_DB = Path(__file__).resolve().parent / "runtime" / "predictions.db"
TOPIC_WORDS = frozenset("call free text stop claim prize win cash reply urgent now today tomorrow home meeting".split())


def masked_excerpt(message):
    return " ".join(word if word in TOPIC_WORDS else "[...]"
                    for word in message.lower().split()[:20])


def enabled():
    return os.environ.get("SMS_HISTORY_ENABLED", "1").lower() not in {"0", "false", "no", "off"}


@contextmanager
def database():
    path = Path(os.environ.get("SMS_HISTORY_DB", DEFAULT_DB))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=10, check_same_thread=False)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
            masked_message TEXT NOT NULL, label TEXT NOT NULL CHECK(label IN ('ham','spam')),
            probability_ham REAL NOT NULL, probability_spam REAL NOT NULL,
            inference_ms REAL NOT NULL, source TEXT NOT NULL, model_version TEXT NOT NULL)""")
        yield db


def record(entries, source, inference_ms):
    if not enabled():
        return
    timestamp = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    rows = ((timestamp, masked_excerpt(message), label, ham, spam, inference_ms, source, MODEL_VERSION)
            for message, label, ham, spam in entries)
    with database() as db:
        db.executemany("""INSERT INTO predictions
            (timestamp, masked_message, label, probability_ham, probability_spam,
             inference_ms, source, model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""", rows)


def conditions(q, label, start, end):
    terms, values = [], []
    if q:
        terms.append("instr(masked_message, lower(?)) > 0")
        values.append(q)
    if label:
        terms.append("label = ?")
        values.append(label)
    if start:
        terms.append("timestamp >= ?")
        values.append(start.isoformat())
    if end:
        terms.append("substr(timestamp,1,10) <= ?")
        values.append(end.isoformat())
    return (" WHERE " + " AND ".join(terms) if terms else ""), values


def listing(filters, page, size):
    clause, args = filters
    with database() as db:
        db.execute("BEGIN")
        total, spam = db.execute("SELECT count(*), count(CASE WHEN label='spam' THEN 1 END) FROM predictions").fetchone()
        count = db.execute("SELECT count(*) FROM predictions" + clause, args).fetchone()[0]
        rows = db.execute("SELECT * FROM predictions" + clause + " ORDER BY id DESC LIMIT ? OFFSET ?",
                          [*args, size, (page-1)*size]).fetchall()
    return {"enabled": enabled(), "total": total, "spam": spam, "ham": total-spam,
            "spam_rate": spam/total if total else 0, "matched": count, "page": page,
            "items": [dict(row) for row in rows]}


def export_rows(filters):
    clause, args = filters
    with database() as db:
        cursor = db.execute("SELECT * FROM predictions" + clause + " ORDER BY id DESC", args)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow([col[0] for col in cursor.description])
        yield buffer.getvalue()
        for row in cursor:
            buffer.seek(0)
            buffer.truncate()
            writer.writerow(row)
            yield buffer.getvalue()


def clear():
    with database() as db:
        return db.execute("DELETE FROM predictions").rowcount
