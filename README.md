# SMS Spam Detection

A TF-IDF logistic regression pipeline caught **120 of 128 spam messages** and incorrectly flagged **8 of 904 legitimate messages** on the held-out assessment split. FastAPI serves the dashboard, loads the saved pipeline once per worker and shares inference code with the CLI. The frontend uses HTML, CSS and vanilla JavaScript. [Model card](MODEL_CARD.md) · [Desktop screenshot](screenshots/dashboard-desktop.png) · [Mobile screenshot](screenshots/dashboard-mobile.png)

## Installation

Use Python 3.13. From the repository root, create and activate a virtual environment.

| Platform | Create | Activate |
|---|---|---|
| Windows PowerShell | `py -3.13 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |
| Linux or macOS | `python3.13 -m venv .venv` | `source .venv/bin/activate` |

```sh
python -m pip install -r requirements-api.txt
python -m pytest -q
python predict.py "Can we meet for lunch today?"
python -m uvicorn api:app --host 127.0.0.1 --port 8765 --no-access-log
```

Open the [dashboard](http://127.0.0.1:8765/) or [interactive API documentation](http://127.0.0.1:8765/docs). For Docker, run `docker build -t sms-observatory .`, then `docker run --rm -p 127.0.0.1:8765:8000 -v sms-history:/app/runtime sms-observatory`.

## Dataset and evaluation

Tiago Agostinho de Almeida and José María Gómez Hidalgo’s *SMS Spam Collection* (2011) contains 5,574 English-language SMS messages. UCI distributes the collection under CC BY 4.0. The repository includes the original data and notices. [UCI dataset](https://doi.org/10.24432/C5CC84) · [License](https://creativecommons.org/licenses/by/4.0/) · [Original notices](data/readme)

Cleaning trims blanks, groups duplicates using case-folded text and collapsed whitespace, and excludes groups with conflicting labels. Removing 415 repeated rows left 4,517 ham and 642 spam messages. The stratified 80/20 split reserved 1,032 messages for testing. Five shuffled stratified training folds compared candidates on spam F1 with seed 42. Each fold fitted its own TF-IDF vocabulary and weights.

| Candidate | Mean CV spam F1 | Fold SD |
|---|---:|---:|
| Majority-class dummy | 0.0000 | 0.0000 |
| Multinomial naïve Bayes | 0.9304 | 0.0102 |
| Logistic regression | 0.9366 | 0.0150 |

The selected model achieved **98.45% accuracy** and **0.9643 macro F1**. Spam precision, recall and F1 were each **0.9375**. The dashboard reads the saved comparison, confusion matrix, aggregate errors and length statistics directly from the assessment reports. [Evaluation](reports/metrics.json) · [Length statistics](reports/length_statistics.csv)

## API

| Route | Input or result |
|---|---|
| GET /health, /model, /analytics | Service readiness, fitted model metadata and assessment reports |
| POST /predict | JSON with a `message` string. Returns a label and both probabilities. |
| POST /explain | Powers the Prediction Explanation section. Accepts the same JSON input and returns signed TF-IDF × coefficient contributions and total spam log-odds. |
| POST /batch | UTF-8 CSV body with a `message` column and Content-Type `text/csv`. Returns record numbers, labels and scores in input order. |
| GET /history | Summary, filtered count and paginated masked records |
| GET /history/export | Download all matching records as CSV |
| DELETE /history | Clear all rows with JSON confirmation `{"confirm":true}` |

Single and batch inference accept nonblank messages up to 4,096 characters. Batch uploads allow 500 records and 1 MiB. Invalid records reject the entire upload.

## Prediction history and privacy

The API initializes `runtime/predictions.db` with Python’s built-in SQLite driver. Successful individual API, CLI and batch predictions store an ID, UTC timestamp, masked excerpt, label, both probabilities, inference time, source and model version. Batch time per row is the batch prediction duration divided by its record count. Explanation requests do not create duplicate entries.

History search matches retained excerpt text. Label and inclusive UTC calendar dates narrow the results. Export follows the same filters across all pages. Summary counts and spam rate cover the entire history. Clearing history requires confirmation and removes every stored row.

Set `SMS_HISTORY_ENABLED=0` before starting the service to disable recording. Existing history remains available for review, export and deletion. The masking policy retains only selected common topic words. Excerpts, timing and scores can still reveal context. SQLite files and downloaded CSVs are unencrypted. Anyone with access to this local service can view or clear its history. Deletion does not remove prior exports or backups.

## Limitations

The historical English corpus does not establish performance on current campaigns, multilingual messages or other traffic distributions. Similar templates can span partitions. The class-weighted probability scores lack deployment calibration. The dashboard is intended for local use.

**AI assistance disclosure (estimate).** Approximately 80% of the implementation was AI-assisted using OpenAI Codex, including code generation, testing and documentation.
