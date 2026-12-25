# from faster_whisper import WhisperModel
# from jiwer import wer, cer
# import pandas as pd

# print("Loading Whisper Small model...")

# model = WhisperModel(
#     "small",
#     device="cpu",
#     compute_type="int8"
# )

# print("Model loaded successfully!")

# # Load English evaluation dataset
# df = pd.read_csv("datasets/speech/english/metadata.csv")

# results = []

# print(f"\nEvaluating {len(df)} English samples...\n")

# for index, sample in df.iterrows():

#     audio_path = sample["audio_path"]
#     reference = str(sample["text"])

#     segments, info = model.transcribe(
#         audio_path,
#         language="en",
#         beam_size=5
#     )

#     prediction = " ".join(
#         segment.text.strip() for segment in segments
#     )

#     sample_wer = wer(reference, prediction)
#     sample_cer = cer(reference, prediction)

#     results.append({
#         "sample": index + 1,
#         "wer": sample_wer,
#         "cer": sample_cer
#     })

#     print(
#         f"Sample {index + 1:02d}/{len(df)} | "
#         f"WER: {sample_wer:.4f} | "
#         f"CER: {sample_cer:.4f}"
#     )

# # Save results
# results_df = pd.DataFrame(results)

# results_df.to_csv(
#     "datasets/speech/english/asr_results.csv",
#     index=False
# )

# # Summary
# print("\n========== ENGLISH ASR SUMMARY ==========")

# print("Total Samples:", len(results_df))
# print("Average WER:", round(results_df["wer"].mean(), 4))
# print("Average CER:", round(results_df["cer"].mean(), 4))

# print("=========================================")
# print("Results saved to datasets/speech/english/asr_results.csv")





from faster_whisper import WhisperModel
from jiwer import wer, cer
import pandas as pd

print("Loading Whisper Small model...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

print("Model loaded successfully!")

df = pd.read_csv("datasets/speech/english/metadata.csv")
results = []

print(f"\nEvaluating {len(df)} English samples...\n")

for index, sample in df.iterrows():
    audio_path = sample["audio_path"]
    reference = str(sample["text"])

    segments, info = model.transcribe(
        audio_path,
        language="en",
        beam_size=5
    )

    prediction = " ".join(
        segment.text.strip() for segment in segments
    ).strip()

    sample_wer = wer(reference, prediction)
    sample_cer = cer(reference, prediction)

    results.append({
        "sample": index + 1,
        "reference": reference,
        "prediction": prediction,
        "wer": sample_wer,
        "cer": sample_cer
    })

    print(
        f"Sample {index + 1:02d}/{len(df)} | "
        f"WER: {sample_wer:.4f} | CER: {sample_cer:.4f}"
    )

results_df = pd.DataFrame(results)

output_path = "datasets/speech/english/asr_results.csv"
results_df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\n========== ENGLISH ASR SUMMARY ==========")
print("Total Samples:", len(results_df))
print("Mean Sample WER:", round(results_df["wer"].mean(), 4))
print("Mean Sample CER:", round(results_df["cer"].mean(), 4))
print("Corpus WER:", round(wer(
    results_df["reference"].tolist(),
    results_df["prediction"].tolist()
), 4))
print("Corpus CER:", round(cer(
    results_df["reference"].tolist(),
    results_df["prediction"].tolist()
), 4))
print("Results saved to", output_path)
print("=========================================")
