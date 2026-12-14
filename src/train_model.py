
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# -----------------------------
# PROJECT PATHS
# -----------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "cleaned_amazon_reviews.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# -----------------------------
# 1. LOAD DATASET
# -----------------------------

print("\nLoading Amazon review dataset...")

data = pd.read_csv(DATA_PATH)

data = data[["Text", "Score"]].dropna()

data["Text"] = data["Text"].astype(str).str.strip()

data = data[data["Text"] != ""]

# Convert ratings into sentiment labels
def assign_sentiment(score):
    if score <= 2:
        return "Negative"
    elif score == 3:
        return "Neutral"
    else:
        return "Positive"


data["sentiment"] = data["Score"].apply(assign_sentiment)

print("\nTotal reviews:", len(data))

print("\nSentiment distribution:")
print(data["sentiment"].value_counts())


# -----------------------------
# 2. PREPARE DATA
# -----------------------------

X = data["Text"]
y = data["sentiment"]


# -----------------------------
# 3. TRAIN-TEST SPLIT
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# -----------------------------
# 4. TF-IDF FEATURE EXTRACTION
# -----------------------------

print("\nConverting reviews into TF-IDF features...")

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
# 5. TRAIN LOGISTIC REGRESSION
# -----------------------------

print("\nTraining Logistic Regression...")

logistic_model = LogisticRegression(
    max_iter=1500,
    class_weight="balanced",
    C=1.0,
    random_state=42
)

logistic_model.fit(
    X_train_vectorized,
    y_train
)

logistic_predictions = logistic_model.predict(
    X_test_vectorized
)

logistic_accuracy = accuracy_score(
    y_test,
    logistic_predictions
)

logistic_macro_f1 = f1_score(
    y_test,
    logistic_predictions,
    average="macro"
)

print("\nLogistic Regression Accuracy:",
      round(logistic_accuracy * 100, 2), "%")

print("Logistic Regression Macro F1:",
      round(logistic_macro_f1, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    logistic_predictions,
    labels=["Negative", "Neutral", "Positive"],
    zero_division=0
))


# -----------------------------
# 6. TRAIN NAIVE BAYES
# -----------------------------

print("\nTraining Multinomial Naive Bayes...")

naive_bayes_model = MultinomialNB()

naive_bayes_model.fit(
    X_train_vectorized,
    y_train
)

nb_predictions = naive_bayes_model.predict(
    X_test_vectorized
)

nb_accuracy = accuracy_score(
    y_test,
    nb_predictions
)

nb_macro_f1 = f1_score(
    y_test,
    nb_predictions,
    average="macro"
)

print("\nNaive Bayes Accuracy:",
      round(nb_accuracy * 100, 2), "%")

print("Naive Bayes Macro F1:",
      round(nb_macro_f1, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    nb_predictions,
    labels=["Negative", "Neutral", "Positive"],
    zero_division=0
))


# -----------------------------
# 7. SELECT BEST MODEL
# -----------------------------
# Macro F1 gives equal importance to all three classes.

if logistic_macro_f1 >= nb_macro_f1:
    best_model = logistic_model
    best_model_name = "Logistic Regression"
    best_predictions = logistic_predictions
    best_accuracy = logistic_accuracy
    best_macro_f1 = logistic_macro_f1
else:
    best_model = naive_bayes_model
    best_model_name = "Multinomial Naive Bayes"
    best_predictions = nb_predictions
    best_accuracy = nb_accuracy
    best_macro_f1 = nb_macro_f1


# -----------------------------
# 8. CONFUSION MATRIX
# -----------------------------

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=["Negative", "Neutral", "Positive"]
)

print(cm)

print("\nClass order:")
print(["Negative", "Neutral", "Positive"])


# -----------------------------
# 9. SAVE MODEL
# -----------------------------

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "sentiment_model.pkl")
)

joblib.dump(
    vectorizer,
    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
)


# -----------------------------
# 10. FINAL RESULTS
# -----------------------------

print("\n--------------------------------")
print("MODEL TRAINING COMPLETED")
print("--------------------------------")

print("Best Model:", best_model_name)

print("Best Accuracy:",
      round(best_accuracy * 100, 2), "%")

print("Best Macro F1:",
      round(best_macro_f1, 4))

print("\nModel files saved successfully!")
