# Model card · SMS Spam Detection

**Artifact.** The FastAPI service and CLI load the word unigram/bigram TF-IDF and Logistic Regression pipeline shipped in `v1.0.0-assessment`. The classifier uses balanced class weights, C=4 and the liblinear solver. Predictions use the highest class probability.

**Intended use.** Demonstrate English-language SMS triage and model evaluation. A reviewer should check flagged messages before taking action. A false positive can hide legitimate communication.

**Data.** Almeida and Gómez Hidalgo’s UCI SMS Spam Collection (2011) supplies 5,574 labeled rows. Cleaning produced 5,159 unique messages, including 642 spam. Cleaning strips whitespace, removes blanks, uses a case-folded whitespace-normalized duplicate key and excludes conflicting groups before splitting. Corpus attribution and original notices accompany the submission. [UCI record](https://doi.org/10.24432/C5CC84) · [Original notices](data/readme)

**Selection.** A stratified 80/20 split with seed 42 reserved 1,032 messages for evaluation. Five shuffled stratified training folds compared majority Dummy, Multinomial Naive Bayes and Logistic Regression. Each fold fitted its own vectorizer. Mean spam F1 was 0.0000, 0.9304 and 0.9366 respectively. The winner was refitted on 4,127 training rows during the assessment. [Training code](train.py) · [Saved scores](reports/metrics.json)

**Held-out evaluation.** Accuracy was 98.45%. Spam precision, recall and F1 were each 0.9375. The model caught 120 of 128 spam messages and flagged 8 of 904 legitimate messages. These figures describe the saved assessment split. [Evaluation artifact](reports/metrics.json)

**Interpretation.** Each local feature contribution equals its transformed TF-IDF value times its spam-oriented coefficient. The intercept plus all active contributions gives the spam log-odds. The dashboard shows up to six features per direction. Unseen tokens supply no feature evidence. Overlapping unigrams and bigrams can share credit.

**Limitations.** This historical English corpus offers limited evidence for current scams, multilingual SMS or deployment-specific prevalence. Related campaign templates may span partitions. Class-weighted scores lack deployment calibration. The assessment includes no temporal, subgroup or external validation. Measure errors on representative, appropriately consented data before operational use.

**AI assistance.** OpenAI Codex assisted with the assessment and implemented the dashboard, tests and documentation.
