"""
train.py - Training script for Invoice Expense Classifier
Run: python train.py
"""

import os
import pickle
import csv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
import re


def preprocess_text(text: str) -> str:
    """Basic text preprocessing."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def train():
    # Load data
    data_path = os.path.join(os.path.dirname(__file__), "data", "training_data.csv")
    texts = []
    categories = []
    with open(data_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(preprocess_text(row["text"]))
            categories.append(row["category"])

    print(f"Loaded {len(texts)} training samples.")
    print(f"Categories: {list(set(categories))}")

    X = texts
    y = categories

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build pipeline: TF-IDF + Logistic Regression
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),   # unigrams + bigrams
            sublinear_tf=True
        )),
        ('clf', LogisticRegression(
            max_iter=1000,
            random_state=42,
            C=1.0
        ))
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {accuracy:.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    model_path = os.path.join(os.path.dirname(__file__), "model", "classifier.pkl")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    train()
