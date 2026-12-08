"""Read UCI's line-oriented TSV without treating SMS quotation marks as CSV syntax."""
import hashlib
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"


def load_data():
    path = ROOT / "data" / "SMSSpamCollection"
    if path.exists():
        content = path.read_bytes()
    else:
        with ZipFile(ROOT / "dataset.zip") as archive:
            content = archive.read("SMSSpamCollection")
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Unexpected corpus checksum. Restore the original UCI file.")
    rows = []
    for line in StringIO(content.decode("utf-8")):
        label, _, message = line.rstrip("\r\n").partition("\t")
        rows.append((label, message))
    return pd.DataFrame(rows, columns=["label", "message"])


def clean(raw):
    frame = raw.copy()
    for col in ["message", "label"]:
        frame[col] = frame[col].fillna("").str.strip()
    audit = {"raw_rows": len(frame), "missing_messages": int(frame.message.eq("").sum()),
             "missing_labels": int(frame.label.eq("").sum())}
    frame = frame.loc[frame.label.ne("") & frame.message.ne("")].copy()
    if not frame.label.isin(["spam", "ham"]).all():
        raise ValueError("Unexpected SMS label")
    frame["key"] = frame.message.str.casefold().str.split().str.join(" ")
    conflicts = frame.groupby("key").label.transform("nunique").gt(1)
    audit.update(repeated_message_rows=int(frame.key.duplicated().sum()),
                 conflicting_messages=int(frame.loc[conflicts, "key"].nunique()),
                 conflicting_rows=int(conflicts.sum()))
    frame = frame.loc[~conflicts].drop_duplicates("key").drop(columns="key")
    audit["clean_rows"] = len(frame)
    return frame, audit

