
import pandas as pd
from faster_whisper import WhisperModel
from jiwer import wer, cer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METADATA = ROOT / "datasets/speech/hinglish/metadata.csv"
OUTPUT = ROOT / "datasets/speech/hinglish/asr_results.csv"

df = pd.read_csv(METADATA)

print(f"Loaded {len(df)} Hinglish samples.")

model = WhisperModel("small", device="cpu", compute_type="int8")

results = []

for index, row in df.iterrows():
    audio_path = ROOT / row["audio_path"]
    reference = str(row["text"]).strip()

    segments, info = model.transcribe(
        str(audio_path),
        language=None,
        beam_size=5
    )

    prediction = " ".join(segment.text.strip() for segment in segments).strip()

    sample_wer = wer(reference, prediction)
    sample_cer = cer(reference, prediction)

    results.append({
        "audio_path": row["audio_path"],
        "reference": reference,
        "prediction": prediction,
        "detected_language": info.language,
        "wer": sample_wer,
        "cer": sample_cer
    })

    print(
        f"{index + 1}/{len(df)} | "
        f"WER: {sample_wer:.3f} | CER: {sample_cer:.3f}"
    )

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n========== HINGLISH ASR RESULTS ==========")
print(f"Samples evaluated: {len(results_df)}")
print(f"Average WER: {results_df['wer'].mean():.4f}")
print(f"Average CER: {results_df['cer'].mean():.4f}")
print(f"Results saved to: {OUTPUT}")
