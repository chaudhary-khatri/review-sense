
import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)


# -----------------------------
# PROJECT PATHS
# -----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "cleaned_amazon_reviews.csv"
)


# -----------------------------
# 1. LOAD DATASET
# -----------------------------

print("\nLoading dataset...")

data = pd.read_csv(DATA_PATH)

data = data[["Text", "Score"]].dropna()

data["Text"] = data["Text"].astype(str).str.strip()

data = data[data["Text"] != ""]


def assign_sentiment(score):
    if score <= 2:
        return "Negative"
    elif score == 3:
        return "Neutral"
    else:
        return "Positive"


data["sentiment"] = data["Score"].apply(assign_sentiment)

X = data["Text"]
y = data["sentiment"]


# -----------------------------
# 2. TRAIN-TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -----------------------------
# 3. TF-IDF
# -----------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words=None,
    ngram_range=(1, 2),
    max_features=30000,
    min_df=2,
    sublinear_tf=True
)

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)


# -----------------------------
# 4. TRAIN BASELINE MODEL
# -----------------------------

print("\nTraining baseline Logistic Regression...")

model = LogisticRegression(
    max_iter=1500,
    class_weight="balanced",
    C=1.0,
    random_state=42
)

model.fit(X_train_vectorized, y_train)


# -----------------------------
# 5. GET CLASS PROBABILITIES
# -----------------------------

probabilities = model.predict_proba(X_test_vectorized)

class_names = list(model.classes_)

negative_index = class_names.index("Negative")
neutral_index = class_names.index("Neutral")
positive_index = class_names.index("Positive")


# -----------------------------
# 6. TEST NEUTRAL THRESHOLDS
# -----------------------------

thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

results = []

print("\nTesting neutral thresholds...")


for threshold in thresholds:

    predictions = []

    for row in probabilities:

        negative_score = row[negative_index]
        neutral_score = row[neutral_index]
        positive_score = row[positive_index]

        # Predict Neutral only when its score
        # reaches the selected threshold.
        if neutral_score >= threshold:
            prediction = "Neutral"

        elif negative_score >= positive_score:
            prediction = "Negative"

        else:
            prediction = "Positive"

        predictions.append(prediction)


    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=["Negative", "Neutral", "Positive"],
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": round(accuracy * 100, 2),
        "Macro F1": round(macro_f1, 4),
        "Negative F1": round(
            report["Negative"]["f1-score"], 4
        ),
        "Neutral F1": round(
            report["Neutral"]["f1-score"], 4
        ),
        "Positive F1": round(
            report["Positive"]["f1-score"], 4
        )
    })


# -----------------------------
# 7. DISPLAY RESULTS
# -----------------------------

results_df = pd.DataFrame(results)

print("\nTHRESHOLD EXPERIMENT RESULTS")

print(results_df.to_string(index=False))

print("\nBaseline reference:")
print("Accuracy: 81.65%")
print("Macro F1: 0.6520")
print("Neutral F1: 0.3611")

print("\nExperiment completed.")
print("No existing model files were modified.")
