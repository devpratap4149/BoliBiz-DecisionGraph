import pandas as pd
import re
import unicodedata
from jiwer import wer, cer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "datasets/speech/hinglish/asr_results.csv"
OUTPUT = ROOT / "datasets/speech/hinglish/asr_normalized_results.csv"


# def normalize_text(text):
#     text = unicodedata.normalize("NFC", str(text))
#     text = text.lower()

#     # Remove punctuation but preserve letters and numbers
#     # text = re.sub(r"[^\w\s]", " ", text)
#     text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)

#     # Normalize whitespace
#     text = re.sub(r"\s+", " ", text).strip()

#     return text

def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text))
    text = text.lower()

    cleaned = []

    for char in text:
        category = unicodedata.category(char)

        if category[0] in ("L", "M", "N") or char.isspace():
            cleaned.append(char)
        else:
            cleaned.append(" ")

    text = "".join(cleaned)
    text = re.sub(r"\s+", " ", text).strip()

    return text


df = pd.read_csv(INPUT)

df["normalized_reference"] = df["reference"].apply(normalize_text)
df["normalized_prediction"] = df["prediction"].apply(normalize_text)

df["normalized_wer"] = df.apply(
    lambda row: wer(
        row["normalized_reference"],
        row["normalized_prediction"]
    ),
    axis=1
)

df["normalized_cer"] = df.apply(
    lambda row: cer(
        row["normalized_reference"],
        row["normalized_prediction"]
    ),
    axis=1
)

df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("========== NORMALIZED HINGLISH RESULTS ==========")
print(f"Samples: {len(df)}")
print(f"Average normalized WER: {df['normalized_wer'].mean():.4f}")
print(f"Average normalized CER: {df['normalized_cer'].mean():.4f}")
print(f"Saved to: {OUTPUT}")