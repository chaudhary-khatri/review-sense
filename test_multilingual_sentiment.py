
from transformers import pipeline

# Load the pretrained multilingual sentiment model
print("Loading multilingual sentiment model...")

classifier = pipeline(
    "text-classification",
    model="airzipm/sentiment-analysis-muril-v2"
)

# Display model labels
print("\nModel labels:")
print(classifier.model.config.id2label)

# Test reviews in three languages
reviews = [
    # English
    "This product is amazing",
    "This product is terrible",
    "The product is okay, nothing special",
    "The quality is average",
    "It is neither good nor bad",

    # Hindi
    "यह प्रोडक्ट बहुत अच्छा है",
    "यह प्रोडक्ट बहुत खराब है",
    "यह ठीक-ठाक है",
    "इसकी क्वालिटी सामान्य है",

    # Hinglish
    "Yeh product bahut accha hai",
    "Yeh product bilkul bekar hai",
    "Product theek hai, kuch khaas nahi",
    "Iski quality average hai"
]

# Analyze every review
for review in reviews:

    results = classifier(review, top_k=None)

    print("\n" + "=" * 50)
    print("Review:", review)
    print("-" * 50)

    # Display all three sentiment scores
    for result in results:
        print(
            result["label"],
            ":",
            round(result["score"] * 100, 2),
            "%"
        )

print("\nAll tests completed!")
