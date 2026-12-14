
import re
from langdetect import detect, LangDetectException


def detect_language(review):
    """
    Supports English and Hindi only.
    Hindi is detected using Devanagari script.
    """

    if not isinstance(review, str) or not review.strip():
        return "Unknown"

    # Hindi written in Devanagari
    if re.search(r"[\u0900-\u097F]", review):
        return "Hindi"

    # Detect English
    try:
        language_code = detect(review)

        if language_code == "en":
            return "English"

        return "Unknown"

    except LangDetectException:
        return "Unknown"
