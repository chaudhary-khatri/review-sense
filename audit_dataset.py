
import pandas as pd

df = pd.read_csv("data/cleaned_amazon_reviews.csv")

# Derive correct labels from star ratings
def assign_sentiment(score):
    if score <= 2:
        return "Negative"
    elif score == 3:
        return "Neutral"
    else:
        return "Positive"


df["correct_sentiment"] = df["Score"].apply(assign_sentiment)

print("\n========== STAR RATING DISTRIBUTION ==========")
print(df["Score"].value_counts().sort_index())

print("\n========== CORRECT SENTIMENT DISTRIBUTION ==========")
print(df["correct_sentiment"].value_counts())

print("\n========== EXISTING LABEL DISTRIBUTION ==========")
print(df["sentiment_category"].value_counts())

print("\n========== LABEL MISMATCHES ==========")

mismatches = df[
    df["sentiment_category"] != df["correct_sentiment"]
]

print("Total mismatches:", len(mismatches))

print("\nMismatch examples:")
print(
    mismatches[
        ["Text", "Score", "sentiment_category", "correct_sentiment"]
    ].head(10).to_string(index=False)
)

print("\n========== DUPLICATE REVIEWS ==========")
print("Duplicate Text:", df["Text"].duplicated().sum())

print("\nAudit completed.")
