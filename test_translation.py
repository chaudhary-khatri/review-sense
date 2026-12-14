
from transformers import MarianMTModel, MarianTokenizer

model_name = "Helsinki-NLP/opus-mt-hi-en"

print("Loading Hindi-to-English translation model...")

tokenizer = MarianTokenizer.from_pretrained(model_name)
model = MarianMTModel.from_pretrained(model_name)

reviews = [
    "यह प्रोडक्ट बहुत खराब है, पैसे बर्बाद हो गए।",
    "यह प्रोडक्ट बहुत अच्छा है। मुझे पसंद आया।",
]

for review in reviews:
    inputs = tokenizer(
        review,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    translated = model.generate(**inputs)

    result = tokenizer.decode(
        translated[0],
        skip_special_tokens=True
    )

    print("\nOriginal:", review)
    print("Translation:", result)

print("\nTranslation test completed!")
