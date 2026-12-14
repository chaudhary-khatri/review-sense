
from pathlib import Path
import re
import pandas as pd

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)


def clean_english(text):
    text = str(text).strip()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# ==========================================
# ENGLISH DATASET
# ==========================================

print("\n========== ENGLISH DATA ==========")

english = pd.read_csv("data/cleaned_amazon_reviews.csv")

english = english[["Text", "Score"]].copy()

english["review"] = english["Text"].apply(clean_english)

english["sentiment"] = english["Score"].map({
    1: "Negative",
    2: "Negative",
    3: "Neutral",
    4: "Positive",
    5: "Positive"
})

english = english.dropna(subset=["review", "sentiment"])
english = english[english["review"].str.len() > 0]
english = english[["review", "sentiment"]]

# 70% train, 30% temporary
en_train, en_temp = train_test_split(
    english,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=english["sentiment"]
)

# Split temporary into 15% validation and 15% test
en_val, en_test = train_test_split(
    en_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=en_temp["sentiment"]
)

en_train.to_csv(OUTPUT / "english_train.csv", index=False, encoding="utf-8-sig")
en_val.to_csv(OUTPUT / "english_validation.csv", index=False, encoding="utf-8-sig")
en_test.to_csv(OUTPUT / "english_test.csv", index=False, encoding="utf-8-sig")

print("Total:", len(english))
print("Train:", len(en_train))
print("Validation:", len(en_val))
print("Test:", len(en_test))

print("\nEnglish training distribution:")
print(en_train["sentiment"].value_counts())


# ==========================================
# HINDI DATASET
# ==========================================

print("\n========== HINDI DATA ==========")

hindi = pd.read_csv(OUTPUT / "hindi_train.csv")
hindi_test = pd.read_csv(OUTPUT / "hindi_test.csv")

hi_train, hi_val = train_test_split(
    hindi,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=hindi["sentiment"]
)

hi_train.to_csv(OUTPUT / "hindi_train_model.csv", index=False, encoding="utf-8-sig")
hi_val.to_csv(OUTPUT / "hindi_validation.csv", index=False, encoding="utf-8-sig")

print("Training:", len(hi_train))
print("Validation:", len(hi_val))
print("Official test:", len(hindi_test))

print("\nHindi training distribution:")
print(hi_train["sentiment"].value_counts())


# ==========================================
# FINAL CHECK
# ==========================================

print("\n========== FILES CREATED ==========")

for file in sorted(OUTPUT.glob("*.csv")):
    print(file.name)

print("\nData splitting completed successfully.")
