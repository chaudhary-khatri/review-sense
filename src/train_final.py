
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["Negative", "Neutral", "Positive"]

CONFIGS = {
    "English": {
        "train_files": ["english_train.csv", "english_validation.csv"],
        "test_file": "english_test.csv",
        "char_analyzer": "char",
        "C": 2.0,
        "model_file": "english_sentiment_pipeline.pkl",
    },
    "Hindi": {
        "train_files": ["hindi_train_model.csv", "hindi_validation.csv"],
        "test_file": "hindi_test.csv",
        "char_analyzer": "char_wb",
        "C": 0.5,
        "model_file": "hindi_sentiment_pipeline.pkl",
    },
}


def load_csv(filename):
    df = pd.read_csv(DATA_DIR / filename)

    return (
        df["review"].fillna("").astype(str),
        df["sentiment"].astype(str),
    )


def build_pipeline(char_analyzer, c_value):
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=40000,
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer=char_analyzer,
                ngram_range=(2, 5),
                max_features=40000,
                min_df=2,
                sublinear_tf=True,
            ),
        ),
    ])

    classifier = LogisticRegression(
        C=c_value,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )

    return Pipeline([
        ("features", features),
        ("classifier", classifier),
    ])


all_metrics = []
all_reports = []

for language, config in CONFIGS.items():

    print("\n" + "=" * 65)
    print(f"FINAL TRAINING AND TESTING: {language}")
    print("=" * 65)

    # Combine training and validation data
    train_parts = [
        load_csv(filename)
        for filename in config["train_files"]
    ]

    X_train = pd.concat(
        [part[0] for part in train_parts],
        ignore_index=True,
    )

    y_train = pd.concat(
        [part[1] for part in train_parts],
        ignore_index=True,
    )

    # Load held-out test data
    X_test, y_test = load_csv(config["test_file"])

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    print("\nTraining final model...")

    pipeline = build_pipeline(
        config["char_analyzer"],
        config["C"],
    )

    pipeline.fit(X_train, y_train)

    # Save the complete pipeline
    model_path = MODEL_DIR / config["model_file"]
    joblib.dump(pipeline, model_path)

    print(f"Saved model: {model_path}")

    # Evaluate on held-out test set
    print("\nEvaluating on held-out test data...")

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro"
    )
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        target_names=LABELS,
        zero_division=0,
        digits=4,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS,
    )

    print(f"\nAccuracy:   {accuracy:.4f}")
    print(f"Macro F1:   {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(matrix)

    # Store overall metrics
    all_metrics.append({
        "Language": language,
        "Training Samples": len(X_train),
        "Test Samples": len(X_test),
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
    })

    # Save confusion matrix
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in LABELS],
        columns=[f"Predicted {label}" for label in LABELS],
    )

    matrix_path = DATA_DIR / f"{language.lower()}_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    all_reports.append(
        f"\n{'=' * 65}\n"
        f"{language.upper()} FINAL TEST RESULTS\n"
        f"{'=' * 65}\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro F1: {macro_f1:.4f}\n"
        f"Weighted F1: {weighted_f1:.4f}\n\n"
        f"Classification Report:\n{report}\n"
        f"Confusion Matrix:\n{matrix}\n"
    )


# Save combined metrics
metrics_df = pd.DataFrame(all_metrics)
metrics_path = DATA_DIR / "final_test_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

# Save complete text reports
reports_path = DATA_DIR / "final_test_reports.txt"
reports_path.write_text(
    "\n".join(all_reports),
    encoding="utf-8",
)

print("\n" + "=" * 65)
print("FINAL TEST SUMMARY")
print("=" * 65)
print(metrics_df.to_string(index=False))

print(f"\nMetrics saved: {metrics_path}")
print(f"Reports saved: {reports_path}")
print("\nFinal models saved successfully.")
