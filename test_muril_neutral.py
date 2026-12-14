
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="airzipm/sentiment-analysis-muril-v2",
    device=-1
)

reviews = [
    "The product is okay, nothing special.",
    "The quality is average.",
    "It is neither good nor bad.",

    "यह प्रोडक्ट ठीक है।",
    "इसकी क्वालिटी सामान्य है।",
    "यह जैसा बताया गया था, वैसा ही है।",

    "Product theek hai, kuch khaas nahi.",
    "Iski quality average hai.",
    "Product na zyada accha hai na zyada kharab."
]

for review in reviews:

    results = classifier(
        review,
        top_k=3,
        truncation=True
    )

    # Handle both possible pipeline output formats
    if results and isinstance(results[0], dict):
        results = [results]

    print("\nReview:", review)

    for item in results[0]:

        print(
            item["label"],
            f"{item['score'] * 100:.2f}%"
        )
