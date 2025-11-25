````markdown
# Twitter Sentiment Analysis – Codex Project Context

This document gives you (the coding assistant) a complete overview of the **Twitter Sentiment Analysis** project so you understand the goals, architecture, and conventions before implementing individual stories.

Later, the user will paste **per-story prompts** (Story 01, Story 02, …).  
Use this file as your “project spec” and the stories as incremental tasks.

---

## 1. Project Goal

Build a **sentiment analysis tool** that classifies tweets into:

- `negative`
- `neutral`
- `positive`

### Functional goals

1. Train a model on a labelled Twitter dataset (offline CSV, e.g. “Twitter US Airline Sentiment” or similar).
2. Use classic NLP + ML:
   - Preprocessing with **NLTK** (and optionally spaCy).
   - Feature extraction with **TF-IDF** (scikit-learn).
   - Classifier (Logistic Regression or Linear SVM).
3. Provide a **command-line interface (CLI)** that can:
   - Train a model from a CSV dataset.
   - Predict sentiment for a single text.
   - Predict sentiment for all rows in a CSV file and save an output CSV.
4. Be clean enough to present as an **internship project**:
   - Modular Python package.
   - Basic tests (pytest).
   - Clear README and architecture explanation.

### Non-functional goals

- Simple, readable code with type hints where reasonable.
- Reasonable performance on a typical dataset (no need for huge deep models).
- Extensible design (easy to swap in a different dataset or model).

---

## 2. Tech Stack & Dependencies

**Language:** Python (3.9+ preferred)

**Core libraries (to be included in `requirements.txt`):**

- `pandas`, `numpy`
- `scikit-learn`
- `nltk`
- `spacy` (optional, for advanced NLP)
- `joblib`
- `python-dotenv`
- `typer` (or `argparse` for CLI)
- `matplotlib` (optional, for confusion matrix plot)
- `pytest` (for tests)

---

## 3. Target Project Structure

The final repo should look roughly like this:

```text
project-root/
  README.md
  requirements.txt        # or pyproject.toml
  .gitignore
  data/
    raw/                  # raw CSV datasets
    processed/            # processed/intermediate files
  models/                 # saved models & vectorizers
  notebooks/              # optional EDA / experimentation
  src/
    twitter_sentiment/
      __init__.py
      config.py           # paths, hyperparameters, TrainingConfig
      logging_utils.py    # get_logger()
      data_loader.py      # load CSV, normalize columns, splits
      preprocessing.py    # clean tweets, tokenize, lemmatize/stem
      features.py         # TF-IDF feature extractor wrapper
      models.py           # SentimentClassifier + training helpers
      evaluation.py       # metrics, reports, confusion matrix
      inference.py        # simple predict_* functions
      cli.py              # command-line interface entrypoint
      api.py              # OPTIONAL FastAPI/Flask app (bonus)
  tests/
    __init__.py
    test_preprocessing.py
    test_features.py
    test_models.py
````

You should **not** assume everything already exists.
Stories will create and gradually fill these files.

---

## 4. High-level Architecture

### 4.1 Modules and Responsibilities

**`config.py`**

* Central place for:

  * Data directories (`DATA_DIR`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`)
  * Models directory (`MODELS_DIR`)
  * Default dataset path.
  * A `TrainingConfig` dataclass with:

    * `test_size`, `val_size`, `random_state`
    * `model_type` (`"logreg"` / `"svm"`)
    * TF-IDF parameters (`max_features`, `ngram_range`, etc.).

**`logging_utils.py`**

* A helper `get_logger(name: str)`:

  * Configures `logging` with a simple formatter and level INFO/DEBUG.
  * Reusable across modules.

---

**`data_loader.py`**

* Functions to load and prepare datasets:

  * `load_csv(path) -> pd.DataFrame`
  * `normalize_columns(df, text_col, label_col) -> df[text, label]`
  * `map_labels(df) -> df`:

    * Map raw labels to integers:

      * `-1` → negative
      * ` 0` → neutral
      * ` 1` → positive
  * `train_val_test_split(df, test_size, val_size, random_state)`:

    * Stratified splitting into train/val/test.

* (Optional later) A stub `TwitterClient` class for live tweet fetching (future work).

---

**`preprocessing.py`**

* Tweet cleaning functions:

  * Remove URLs, `@mentions`, `#` signs (but keep the word), extra whitespace, etc.
  * Lowercase, basic normalization of repeated characters.

* NLP helpers using **NLTK**:

  * `initialize_nltk()` to download resources (stopwords, punkt, wordnet) lazily.
  * `tokenize_and_normalize(text)`:

    * Tokenize
    * Remove stopwords
    * Lemmatize or stem (configurable)

* Higher-level functions:

  * `clean_tweet(text: str) -> str`
  * `preprocess_texts(texts: List[str]) -> List[str]`
    (returns cleaned, normalized strings ready for TF-IDF).

* Optional: spaCy-based lemmatization helpers for future extension.

---

**`features.py`**

* A thin wrapper around scikit-learn `TfidfVectorizer`:

  ```python
  class TfidfFeatureExtractor:
      def __init__(...):
          ...

      def fit(self, texts: List[str]):
          ...

      def transform(self, texts: List[str]):
          ...

      def fit_transform(self, texts: List[str]):
          ...

      def save(self, path: Path):
          ...

      @classmethod
      def load(cls, path: Path) -> "TfidfFeatureExtractor":
          ...
  ```

* Configurable with:

  * `max_features`
  * `ngram_range`
  * Other sensible defaults.

---

**`models.py`**

* A unified `SentimentClassifier` class that ties feature extraction + model:

  * Attributes:

    * `model` (LogisticRegression or LinearSVC)
    * `feature_extractor` (TfidfFeatureExtractor)
  * Methods:

    * `fit(train_texts, train_labels, val_texts=None, val_labels=None)`
    * `predict(texts)`
    * `predict_proba(texts)` (if supported).
    * `save(model_dir: Path)`
    * `load(model_dir: Path)` (classmethod or function).

* A higher-level helper `train_and_evaluate(config, data_path)` that:

  * Loads data.
  * Splits into train/val/test.
  * Preprocesses texts.
  * Fits feature extractor and model.
  * Evaluates on val/test.
  * Saves artifacts to `models/`.
  * Returns metrics.

---

**`evaluation.py`**

* Utility functions to compute and display metrics:

  * `evaluate_classifier(model, texts, labels) -> Dict[str, Any]`:

    * Accuracy
    * Precision, recall, F1 (macro & per-class)
    * `classification_report`
  * `plot_confusion_matrix(...)` (optional): generates a labeled confusion matrix plot.

---

**`inference.py`**

* Simple, user-friendly functions:

  * `load_pipeline(model_dir: Path) -> SentimentClassifier` (or similar)
  * `predict_text(text: str) -> str/int`
  * `predict_batch(texts: List[str]) -> List[str/int]`

---

**`cli.py`**

* Entry point for CLI commands, using `argparse` or `typer`.

  Commands we want:

  1. `train`

     * Inputs: `--data-path`, `--test-size`, `--val-size`, `--model-type`, etc.
     * Calls `train_and_evaluate(...)`.
  2. `predict`

     * Inputs: `--text`, `--model-dir`.
     * Prints predicted label + optional probabilities.
  3. `predict-file`

     * Inputs: `--input`, `--output`, `--model-dir`.
     * Reads CSV with column `text`, writes CSV with added prediction columns.

* The repo should support:

  ```bash
  python -m twitter_sentiment train --data-path data/raw/airline_tweets.csv
  python -m twitter_sentiment predict --text "This flight was amazing!"
  python -m twitter_sentiment predict-file --input data/raw/tweets.csv --output data/processed/tweets_with_preds.csv
  ```

---

**`api.py` (optional bonus)**

* Minimal HTTP API using FastAPI or Flask:

  * `POST /predict` with JSON `{ "text": "..." }`
  * Returns JSON `{ "label": "...", "score": 0.92 }`

This API is a **“nice to have”**, not mandatory for the internship requirements.

---

## 5. Data & Labels

* We assume a **3-class tweet sentiment dataset** with at least:

  * A text column (e.g. `text`, `tweet`, `tweet_text`)
  * A label column (e.g. `airline_sentiment`, `label`)
* During ingestion we:

  * Normalize column names to `text` and `label`.
  * Map labels to integers:

    * `negative` → `-1`
    * `neutral`  → `0`
    * `positive` → `1`
* All downstream code uses these integer labels; the CLI / user-facing parts can convert back to human-readable strings when printing.

---

## 6. Testing & Quality Expectations

* Use **pytest** for basic tests:

  * `test_preprocessing.py`

    * Checks cleaning (URLs removed, mentions removed, hashtags handled).
  * `test_features.py`

    * Checks TF-IDF fit/transform and save/load.
  * `test_models.py`

    * Trains on a tiny toy dataset and verifies:

      * No errors on train/predict.
      * Predictions have correct length and label range (−1, 0, 1).

* Coding style:

  * Prefer explicit, readable code.
  * Add **docstrings** to public functions/classes.
  * Use type hints for function arguments and return types where reasonable.

* Logging:

  * Use `logging_utils.get_logger` instead of `print` for non-debug output inside modules.
  * CLI can use `print` for user-facing messages.

---

## 7. Story Backlog (High-Level Index)

Detailed prompts for each story will be pasted separately.
This is the **index** of what the stories will cover:

1. **Story 01 – Project skeleton**
   Create base folders/files, minimal `README.md`, `requirements.txt`, `src/twitter_sentiment` package, and a dummy test.

2. **Story 02 – Config & logging**
   Implement `config.py` with `TrainingConfig` and `logging_utils.get_logger`.

3. **Story 03 – CSV loading & label normalization**
   Implement `load_csv`, `normalize_columns`, `map_labels`.

4. **Story 04 – Train/val/test split**
   Add stratified splitting helper.

5. **Story 05 – EDA notebook (optional)**
   Simple notebook/script to inspect data and class distribution.

6. **Story 06 – Basic tweet cleaning**
   Implement `clean_tweet` and normalization helpers.

7. **Story 07 – NLTK tokenize/stopwords/lemmatization**
   Implement `initialize_nltk`, `tokenize_and_normalize`, `preprocess_texts`.

8. **Story 08 – Optional spaCy helpers**
   Add spaCy-based preprocessing (optional).

9. **Story 09 – TF-IDF feature extractor wrapper**
   Implement `TfidfFeatureExtractor` with save/load.

10. **Story 10 – Baseline sentiment model (LogReg)**
    Implement `SentimentClassifier` for Logistic Regression.

11. **Story 11 – Evaluation utilities**
    Implement metrics, classification report, optional confusion matrix.

12. **Story 12 – End-to-end training helper**
    Implement `train_and_evaluate(config, data_path)`.

13. **Story 13 – SVM support (optional)**
    Allow `SentimentClassifier` to use Linear SVM as alternative model.

14. **Story 14 – CLI: train command**
    Implement `python -m twitter_sentiment train ...`.

15. **Story 15 – CLI: predict single text**
    Implement `python -m twitter_sentiment predict --text "..."`
    using saved model.

16. **Story 16 – CLI: predict from CSV**
    Implement `predict-file` subcommand to label many tweets.

17. **Story 17 – Optional API service**
    Implement simple FastAPI/Flask app (bonus, if requested).

18. **Story 18 – Tests for preprocessing & features**
    Add pytest tests for cleaning and TF-IDF.

19. **Story 19 – Tests for training & inference**
    Add pytest tests for model pipeline on toy data.

20. **Story 20 – README polish**
    Improve README with architecture, commands, examples.

21. **Story 21 – Config file / .env integration (optional)**
    Support config from YAML/JSON and environment variables.

22. **Story 22 – Twitter API stub (future work)**
    Add a stub client for live tweets (may remain unimplemented due to API costs).

---

## 8. How to Use This with Codex

When you (Codex) receive a **story prompt** from the user:

1. **Read this document first** to understand the project architecture and conventions.
2. **Locate the files** mentioned in the story (create them if they don’t exist).
3. Implement or modify code **only where needed**:

   * Respect existing structure and naming.
   * Keep changes minimal but clean.
4. Ensure:

   * The code is valid Python.
   * Imports are correct (relative imports from `twitter_sentiment`).
   * You don’t break previously-implemented functionality.
5. Where tests exist, make a best effort to keep them passing (or update them sensibly if requirements change).
6. Prefer small, cohesive functions over one giant function.
7. Update docstrings and README when the story explicitly asks for it.

The user will now paste **Story 01** (and later Story 02, 03, …) as separate prompts.
Use this markdown file as the background spec for all those tasks.

```
::contentReference[oaicite:0]{index=0}
```
