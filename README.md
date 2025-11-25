# Twitter Sentiment Analysis

This project implements a sentiment analysis tool for Twitter data.
It classifies tweets into three classes:

- Negative
- Neutral
- Positive

The project uses classic NLP + machine learning, with:

- Text preprocessing using NLTK (and optionally spaCy)
- Feature extraction using TF-IDF (scikit-learn)
- Classifiers such as Logistic Regression or Linear SVM

The code is organized as a Python package under `src/twitter_sentiment`
and exposes a command-line interface (CLI) for:

- Training a sentiment model on a labeled CSV dataset
- Predicting sentiment for a single text
- Predicting sentiment for all rows in a CSV file

Further details on architecture and tasks are described in the project context document
(e.g., `PROJECT_CONTEXT.md`).
