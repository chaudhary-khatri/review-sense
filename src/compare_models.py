
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

RANDOM_STATE = 42
DATA_DIR = Path("data/processed")

LANGUAGES = {
    "English": {
        "train": "english_train.csv",
        "validation": "english_validation.csv",
        "min_df": 2
    },
    "Hindi": {
        "train": "hindi_train_model.csv",
        "validation": "hindi_validation.csv",
        "min_df": 2
    }
}


def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)

    df = df.dropna(subset=["review", "sentiment"])
    df["review"] = df["review"].astype(str)

    return df["review"], df["sentiment"]


def make_vectorizer(language, feature_type):
    if feature_type == "word":
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=50000,
            min_df=LANGUAGES[language]["min_df"],
            sublinear_tf=True,
            strip_accents=None
        )

    if feature_type == "word_char":
        return FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=40000,
                    min_df=LANGUAGES[language]["min_df"],
                    sublinear_tf=True
                )
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    max_features=40000,
                    min_df=2,
                    sublinear_tf=True
                )
            )
        ])


def get_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
            random_state=RANDOM_STATE
        ),

        "Linear SVM": LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Multinomial Naive Bayes": MultinomialNB(
            alpha=0.5
        )
    }


results = []

for language, config in LANGUAGES.items():

    print("\n" + "=" * 70)
    print("LANGUAGE:", language)
    print("=" * 70)

    X_train, y_train = load_data(config["train"])
    X_val, y_val = load_data(config["validation"])

    for feature_type in ["word", "word_char"]:

        # Naive Bayes uses word TF-IDF in this experiment
        model_names = (
            ["Logistic Regression", "Linear SVM",
             "Multinomial Naive Bayes"]
            if feature_type == "word"
            else ["Logistic Regression", "Linear SVM"]
        )

        for model_name in model_names:

            print("\n" + "-" * 55)
            print(model_name, "|", feature_type)

            vectorizer = make_vectorizer(
                language,
                feature_type
            )

            X_train_vec = vectorizer.fit_transform(X_train)
            X_val_vec = vectorizer.transform(X_val)

            model = get_models()[model_name]

            model.fit(X_train_vec, y_train)
            predictions = model.predict(X_val_vec)

            accuracy = accuracy_score(y_val, predictions)
            macro_f1 = f1_score(
                y_val,
                predictions,
                average="macro"
            )

            weighted_f1 = f1_score(
                y_val,
                predictions,
                average="weighted"
            )

            print(f"Accuracy: {accuracy:.4f}")
            print(f"Macro F1: {macro_f1:.4f}")
            print(f"Weighted F1: {weighted_f1:.4f}")

            print("\nClassification Report:")
            print(
                classification_report(
                    y_val,
                    predictions,
                    zero_division=0
                )
            )

            results.append({
                "Language": language,
                "Model": model_name,
                "Features": feature_type,
                "Accuracy": accuracy,
                "Macro F1": macro_f1,
                "Weighted F1": weighted_f1
            })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["Language", "Macro F1"],
    ascending=[True, False]
)

results_df.to_csv(
    DATA_DIR / "model_comparison_results.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL VALIDATION COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro F1": "{:.4f}".format,
            "Weighted F1": "{:.4f}".format
        }
    )
)

print("\nResults saved to:")
print(DATA_DIR / "model_comparison_results.csv")
