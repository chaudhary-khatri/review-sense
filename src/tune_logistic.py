
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

DATA_DIR = Path("data/processed")
C_VALUES = [0.25, 0.5, 1.0, 2.0, 4.0]
CLASS_WEIGHTS = ["balanced", None]
CHAR_ANALYZERS = ["char", "char_wb"]

LANGUAGES = {
    "English": ("english_train.csv", "english_validation.csv"),
    "Hindi": ("hindi_train_model.csv", "hindi_validation.csv")
}


def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)
    return (
        df["review"].astype(str),
        df["sentiment"].astype(str)
    )


def build_features(char_analyzer):
    return FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=40000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer=char_analyzer,
                ngram_range=(2, 5),
                max_features=40000,
                min_df=2,
                sublinear_tf=True
            )
        )
    ])


all_results = []

for language, filenames in LANGUAGES.items():

    print("\n" + "=" * 65)
    print("TUNING:", language)
    print("=" * 65)

    X_train, y_train = load_data(filenames[0])
    X_val, y_val = load_data(filenames[1])

    language_results = []

    for char_analyzer in CHAR_ANALYZERS:

        print("\nPreparing features:", char_analyzer)

        vectorizer = build_features(char_analyzer)

        X_train_vec = vectorizer.fit_transform(X_train)
        X_val_vec = vectorizer.transform(X_val)

        for class_weight in CLASS_WEIGHTS:
            for c_value in C_VALUES:

                model = LogisticRegression(
                    C=c_value,
                    max_iter=2000,
                    class_weight=class_weight,
                    random_state=42
                )

                model.fit(X_train_vec, y_train)
                predictions = model.predict(X_val_vec)

                result = {
                    "Language": language,
                    "Char Analyzer": char_analyzer,
                    "C": c_value,
                    "Class Weight": str(class_weight),
                    "Accuracy": accuracy_score(y_val, predictions),
                    "Macro F1": f1_score(
                        y_val,
                        predictions,
                        average="macro"
                    ),
                    "Weighted F1": f1_score(
                        y_val,
                        predictions,
                        average="weighted"
                    )
                }

                language_results.append(result)
                all_results.append(result)

                print(
                    f"C={c_value:<4} "
                    f"weight={str(class_weight):<8} "
                    f"Macro F1={result['Macro F1']:.4f} "
                    f"Accuracy={result['Accuracy']:.4f}"
                )

    results_df = pd.DataFrame(language_results)
    results_df = results_df.sort_values(
        "Macro F1",
        ascending=False
    )

    print("\nTOP 5 CONFIGURATIONS:", language)

    print(results_df.head(5).to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro F1": "{:.4f}".format,
            "Weighted F1": "{:.4f}".format
        }
    ))

    best = results_df.iloc[0]

    print("\nBEST CONFIGURATION:")
    print(best.to_string())

    # Refit the best configuration to display its report
    best_vectorizer = build_features(best["Char Analyzer"])

    X_train_best = best_vectorizer.fit_transform(X_train)
    X_val_best = best_vectorizer.transform(X_val)

    best_model = LogisticRegression(
        C=float(best["C"]),
        max_iter=2000,
        class_weight=(
            None if best["Class Weight"] == "None"
            else "balanced"
        ),
        random_state=42
    )

    best_model.fit(X_train_best, y_train)
    best_predictions = best_model.predict(X_val_best)

    print("\nBEST MODEL CLASSIFICATION REPORT:")
    print(classification_report(
        y_val,
        best_predictions,
        zero_division=0
    ))


final_results = pd.DataFrame(all_results)

final_results.to_csv(
    DATA_DIR / "logistic_tuning_results.csv",
    index=False
)

print("\nAll tuning results saved to:")
print(DATA_DIR / "logistic_tuning_results.csv")
