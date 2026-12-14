
from src.language import detect_language, translate_to_english

reviews = [
    "This product is amazing",
    "यह प्रोडक्ट बहुत खराब है, पैसे बर्बाद हो गए।",
    "Yeh product bahut accha hai"
]

for review in reviews:
    language = detect_language(review)
    translated = translate_to_english(review, language)

    print("\nOriginal:", review)
    print("Detected language:", language)
    print("English text:", translated)
