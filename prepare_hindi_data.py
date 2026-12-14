
import re
import unicodedata
from pathlib import Path

import pandas as pd

BASE = Path("data/hindi_source/data")
OUTPUT = Path("data/processed")

OUTPUT.mkdir(parents=True, exist_ok=True)

train = pd.read_excel(BASE / "train.xlsx")
test = pd.read_excel(BASE / "test.xlsx")

def clean_text(text):
    text = str(text)
    text = unicodedata.normalize("NFKC", text)

    # Remove common mojibake fragments
    text = re.sub(r"à¤[^\s]*", " ", text)
    text = re.sub(r"à¥[^\s]*", " ", text)
    text = re.sub(r"â[^\s]*", " ", text)
    text = re.sub(r"ð[^\s]*", " ", text)

    # Keep Hindi, English, digits and useful punctuation
    text = re.sub(
        r"[^\w\s\u0900-\u097F.,!?।:;()'\"%+-]",
        " ",
        text
    )

    text = re.sub(r"\s+", " ", text).strip()
    return text

def prepare(df):
    df = df.copy()

    df["review"] = (
        df["title_hindi"].fillna("").astype(str)
        + " "
        + df["content_hindi"].fillna("").astype(str)
    )

    df["review"] = df["review"].apply(clean_text)
    df["sentiment"] = df["labels"].str.strip().str.capitalize()

    df = df[df["review"].str.len() > 0]
    df = df.drop_duplicates(subset=["review"])

    return df[["review", "sentiment"]].reset_index(drop=True)

train_clean = prepare(train)
test_clean = prepare(test)

# Keep overlapping reviews in test, remove them from training
test_reviews = set(test_clean["review"])

before_overlap = len(train_clean)

train_clean = train_clean[
    ~train_clean["review"].isin(test_reviews)
].reset_index(drop=True)

removed_overlap = before_overlap - len(train_clean)

train_clean.to_csv(
    OUTPUT / "hindi_train.csv",
    index=False,
    encoding="utf-8-sig"
)

test_clean.to_csv(
    OUTPUT / "hindi_test.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== FINAL HINDI DATA ==========")

print("Training rows:", len(train_clean))
print("Test rows:", len(test_clean))
print("Training overlap removed:", removed_overlap)

print("\nTraining distribution:")
print(train_clean["sentiment"].value_counts())

print("\nTest distribution:")
print(test_clean["sentiment"].value_counts())

print("\nRemaining overlap:",
      len(set(train_clean["review"]) & set(test_clean["review"])))

print("\nSample cleaned reviews:")
for _, row in train_clean.head(5).iterrows():
    print("\nSentiment:", row["sentiment"])
    print("Review:", row["review"][:250])

print("\nSaved files in:", OUTPUT.resolve())
