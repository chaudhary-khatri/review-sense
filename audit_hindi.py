
import pandas as pd
import re
import unicodedata

BASE = "data/hindi_source/data"

train = pd.read_excel(f"{BASE}/train.xlsx")
test = pd.read_excel(f"{BASE}/test.xlsx")

def normalize(text):
    text = str(text).strip().lower()
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    return text

for df in [train, test]:
    df["combined_text"] = (
        df["title_hindi"].fillna("").astype(str)
        + " "
        + df["content_hindi"].fillna("").astype(str)
    ).str.strip()

    df["normalized_text"] = df["combined_text"].apply(normalize)

print("\n========== DUPLICATE AUDIT ==========")

print("Train duplicate reviews:",
      train["normalized_text"].duplicated().sum())

print("Test duplicate reviews:",
      test["normalized_text"].duplicated().sum())

train_texts = set(train["normalized_text"])
test_texts = set(test["normalized_text"])

overlap = train_texts.intersection(test_texts)

print("Train-test overlapping reviews:", len(overlap))

print("\n========== RATING-LABEL AUDIT ==========")

def expected_label(rating):
    if rating in [1, 2]:
        return "Negative"
    elif rating == 3:
        return "Neutral"
    else:
        return "Positive"

for df in [train, test]:
    df["expected_label"] = df["rating"].apply(expected_label)

    mismatches = df[
        df["labels"] != df["expected_label"]
    ]

    print("\nDataset mismatches:", len(mismatches))
    print(mismatches[
        ["rating", "labels", "expected_label"]
    ].head(10).to_string(index=False))

print("\n========== TEXT QUALITY ==========")

for name, df in [("TRAIN", train), ("TEST", test)]:
    print(f"\n{name}")
    print("Empty reviews:",
          (df["normalized_text"].str.len() == 0).sum())

    suspicious = df[
        df["combined_text"].str.contains(
            r"ð|Ã|�",
            regex=True,
            na=False
        )
    ]

    print("Potential encoding issues:", len(suspicious))

    if not suspicious.empty:
        print(suspicious[
            ["title_hindi", "content_hindi"]
        ].head(3).to_string(index=False))

print("\n========== AUDIT COMPLETE ==========")
