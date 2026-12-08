# SMS Spam Detection · Set D

A TF-IDF logistic regression model caught **120 of 128 spam messages** in a held-out set of 1,032 SMS messages. It incorrectly flagged eight legitimate messages. Both spam precision and recall were 93.75%.

## Run the dashboard

Open **http://127.0.0.1:8765/** after starting Uvicorn with the commands below. This branch serves the original assessment model and reports. The local upgrade uses HTML, CSS and vanilla JavaScript, with no frontend build step. [Model card](MODEL_CARD.md)

| Route | Purpose |
|---|---|
| GET / | Interactive dashboard with single and batch inference |
| GET /health | Readiness of the model and evaluation artifacts |
| GET /model | Fitted classifier, vocabulary size, labels and assessment version |
| GET /analytics | Saved metrics, class counts, length statistics and grouped errors |
| POST /predict | Original JSON inference contract |
| POST /explain | Same JSON input, with signed local contributions, intercept and total log-odds |
| POST /batch | Raw UTF-8 CSV body with Content-Type text/csv |
| GET /docs | Swagger UI |

Batch requests accept one message column and optional extra columns, up to 500 records, 1 MiB and 4,096 characters per SMS. The downloadable CSV contains one-based record numbers, labels and both scores in source order. Validation rejects the entire upload on the first invalid record. Submitted text stays in request memory. Application logs contain route templates, status codes and elapsed time. Each server process loads its own copy of the trusted bundled pipeline.

[Desktop screenshot](screenshots/dashboard-desktop.png) · [Mobile screenshot](screenshots/dashboard-mobile.png)

## Install and demonstrate

Run commands from the repository root or extracted submission directory. The saved model is ready for prediction. The verified Windows environment used Anaconda Python 3.13.9.

```powershell
$python = 'C:\Users\Admin\anaconda3\python.exe'
$env:PATH = "C:\Users\Admin\anaconda3\Library\bin;$env:PATH"
$env:MPLCONFIGDIR = Join-Path $env:TEMP 'sms-spam-mpl'
& $python -m pytest -q
& $python predict.py "URGENT claim your free cash prize now"
& $python -m uvicorn api:app --host 127.0.0.1 --port 8765 --no-access-log
```

### Portable installation

Use Python 3.13 to match the verified environment. On Windows with the Python launcher, create a local environment and install the core and API dependencies together.

```powershell
py -3.13 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-api.txt
& $python -m pytest -q
& $python predict.py "Can we meet for lunch today?"
& $python -m uvicorn api:app --host 127.0.0.1 --port 8765 --no-access-log
```

On macOS or Linux, use the following commands.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-api.txt
.venv/bin/python -m pytest -q
.venv/bin/python predict.py "Can we meet for lunch today?"
.venv/bin/python -m uvicorn api:app --host 127.0.0.1 --port 8765 --no-access-log
```

For a core-only installation, use `requirements.txt` and run `python -m pytest -q test_project.py` with the same interpreter. To deliberately regenerate the model and reports, run `& $python train.py` in PowerShell or `.venv/bin/python train.py` on macOS or Linux.

## Corpus and data quality

The UCI SMS Spam Collection from Almeida and Gómez Hidalgo contains English-language SMS labeled **ham** (legitimate) or **spam**. The loader reads UTF-8, splits each line at its first tab, and verifies the data file's SHA-256 against the digest in `dataset.py`. It can also read the original member from dataset.zip when that archive is supplied. For a fresh copy, download the collection from UCI and place `SMSSpamCollection` in `data/`. [UCI dataset](https://doi.org/10.24432/C5CC84) · [Bundled source notes](data/readme)

**Dataset attribution.** Tiago Agostinho de Almeida and José María Gómez Hidalgo, *SMS Spam Collection* (2011), UCI Machine Learning Repository. UCI licenses the corpus under CC BY 4.0, which permits redistribution with attribution. The repository includes the original corpus and its accompanying copyright and disclaimer notices. Training applies the cleaning steps below in memory. [UCI dataset and license record](https://doi.org/10.24432/C5CC84) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Original notices](data/readme)

| Audit stage | Ham | Spam | Total |
|---|---:|---:|---:|
| Source | 4,827 | 747 | 5,574 |
| After cleaning | 4,517 | 642 | 5,159 |
| Training | 3,613 | 514 | 4,127 |
| Held-out test | 904 | 128 | 1,032 |

The audit found zero missing or blank messages and zero missing labels. Case-folding and collapsing whitespace identified 415 repeated rows and zero messages with conflicting labels. Cleaning keeps the first text for each duplicate group, excludes entire conflicting groups, and runs before splitting. The normalized key serves only to identify duplicates.

Spam had a median length of 148 characters and 25 words, compared with 53 characters and 11 words for ham. Means were 137.4 and 70.9 characters respectively. The length plot shows the full distribution, including the long ham tail. [Class counts](reports/class_counts.png) · [Length distribution](reports/message_lengths.png) · [Class-wise summary statistics](reports/length_statistics.csv)

## Model selection and evaluation

An 80/20 stratified split reserves the test set. Five shuffled, stratified folds on the training set compare the candidates. Both splitting steps use seed 42. Each fold fits its own word unigram/bigram TF-IDF vocabulary and inverse document frequencies on its training partition. All candidates use sublinear term frequency. Mean spam F1 gives equal weight to spam precision and recall when ranking candidates.

### Why does fitting TF-IDF before the split leak information?

TF-IDF learns a vocabulary and a document frequency for each term. For example, if "voucher" appears in held-out messages, fitting on the full corpus lets those messages affect its inverse document frequency and therefore the weight assigned to training examples. Even without labels, the representation has used information that would be unavailable when classifying a new SMS. Validation scores can consequently misrepresent performance.

The same issue arises if the vectorizer is fitted on the entire training set before cross-validation. Here scikit-learn clones the whole pipeline for each fold. Its vectorizer learns from that fold's training texts, then transforms the validation texts with the learned weights. After selection, the winner learns a fresh vocabulary and weights from the 4,127 training texts. The saved pipeline uses those weights for the held-out set and for future predictions.

| Candidate | Configuration | Mean CV spam F1 | Fold SD |
|---|---|---:|---:|
| Dummy | Always predicts the majority class | 0.0000 | 0.0000 |
| Multinomial naïve Bayes | Smoothing alpha 0.1 | 0.9304 | 0.0102 |
| Logistic regression | Balanced class weights, C = 4, liblinear | **0.9366** | 0.0150 |

The winning pipeline was refit on all 4,127 training rows. Its default decision rule yielded **98.45% accuracy**, **0.9375 spam F1**, and **0.9643 macro F1** on held-out data.

| Actual class | Predicted ham | Predicted spam |
|---|---:|---:|
| Ham | 896 | 8 |
| Spam | 8 | 120 |

The metrics file includes individual fold scores, class-wise precision and recall, and macro and weighted averages. The error CSV contains all 16 mistakes with their spam scores. Excerpts retain only a small allowlist of common topic words and mask all other tokens. [Metrics](reports/metrics.json) · [Confusion matrix](reports/confusion_matrix.png) · [Masked errors](reports/misclassifications.csv)

## Prediction

The CLI and API use the same serialized vectorizer and classifier. Both accept one nonblank message of up to 4,096 characters. The CLI returns JSON on success and a nonzero exit code for invalid input. The spam example in the Windows demonstration returned the following output.

```json
{"label": "spam", "probabilities": {"ham": 0.004729730181161851, "spam": 0.9952702698188381}}
```

## Optional FastAPI service

With uvicorn running, submit a prediction from a second PowerShell terminal. The API schema is also available locally at `/docs`. Invalid requests return HTTP 422.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/predict `
    -ContentType 'application/json' -Body '{"message":"Can we meet for lunch today?"}'
```

## Assessment limitations and original verification

The corpus reflects historical English SMS and specific collection sources. New scams, other languages, and messages containing unfamiliar spellings can produce different error rates. Similar campaign templates can still occur across folds after duplicate removal. The random holdout measures performance within this corpus. The class-weighted probability scores have not been calibrated against present-day traffic.

The final audit used the saved joblib pipeline on the original held-out split. Its classification report and confusion matrix matched the recorded metrics. The five stored fold scores per candidate reproduced the reported means and standard deviations. All three PNG figures decoded at 960 ? 720, the class-wise length statistics matched the corpus, and all 16 error excerpts contained only masking placeholders and allowlisted topic words.

All 15 tests passed (nine mandatory and six API cases). Starlette emitted one deprecation warning for its HTTPX test client. A live uvicorn run on port 8765 returned HTTP 200 for both example predictions and for `/docs`, and HTTP 422 for a blank message. The live predictions and class probabilities matched the saved pipeline.

**AI assistance disclosure.** OpenAI Codex wrote the implementation, tests, and documentation, ran the local training and evaluation, and summarized the generated outputs.

## Upgrade verification and packaging

Run the full suite with the API dependencies installed. The local Windows run passed all 33 tests, including the original 15. One Starlette HTTPX TestClient deprecation warning remains. Tests check the tagged confusion matrix, local feature math, API and CLI compatibility, CSV validation and privacy. The upgrade used the saved model throughout.

The separate upgraded submission ZIP includes the source, saved artifacts, tests, model card and container configuration. The baseline is tagged v1.0.0-assessment. GitHub Actions is configured to run the suite on Python 3.13. For container use, build and run from the project root with the following commands. The local verification environment had no running Docker daemon.

```sh
docker build -t sms-observatory .
docker run --rm -p 127.0.0.1:8765:8000 sms-observatory
```

The dashboard is intended for local demonstration. Public deployment requires operational controls such as authentication, TLS and rate limiting. OpenAI Codex also implemented and tested this upgrade.
