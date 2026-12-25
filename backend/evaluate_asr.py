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

# # Load Hindi evaluation dataset
# df = pd.read_csv("datasets/speech/hindi/metadata.csv")

# results = []

# print(f"\nEvaluating {len(df)} Hindi samples...\n")

# for index, sample in df.iterrows():

#     audio_path = sample["audio_path"]

#     # Original and normalized references
#     verbatim_reference = str(sample["verbatim"])
#     normalized_reference = str(sample["normalized"])

#     segments, info = model.transcribe(
#         audio_path,
#         language="hi",
#         beam_size=5
#     )

#     prediction = " ".join(
#         segment.text.strip() for segment in segments
#     )

#     # Calculate both evaluation metrics
#     verbatim_wer = wer(verbatim_reference, prediction)
#     verbatim_cer = cer(verbatim_reference, prediction)

#     normalized_wer = wer(normalized_reference, prediction)
#     normalized_cer = cer(normalized_reference, prediction)

#     results.append({
#         "sample": index + 1,
#         "verbatim_wer": verbatim_wer,
#         "verbatim_cer": verbatim_cer,
#         "normalized_wer": normalized_wer,
#         "normalized_cer": normalized_cer
#     })

#     print(
#         f"Sample {index + 1:02d}/{len(df)} | "
#         f"WER: {verbatim_wer:.4f} | "
#         f"CER: {verbatim_cer:.4f}"
#     )

# # Save individual results
# results_df = pd.DataFrame(results)
# results_df.to_csv(
#     "datasets/speech/hindi/asr_results.csv",
#     index=False
# )

# # Calculate averages
# print("\n========== HINDI ASR SUMMARY ==========")

# print("Total Samples:", len(results_df))

# print(
#     "Average Verbatim WER:",
#     round(results_df["verbatim_wer"].mean(), 4)
# )

# print(
#     "Average Verbatim CER:",
#     round(results_df["verbatim_cer"].mean(), 4)
# )

# print(
#     "Average Normalized WER:",
#     round(results_df["normalized_wer"].mean(), 4)
# )

# print(
#     "Average Normalized CER:",
#     round(results_df["normalized_cer"].mean(), 4)
# )

# print("=======================================")
# # print("Results saved to datasets/speech/hindi/asr_results.csv")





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

df = pd.read_csv("datasets/speech/hindi/metadata.csv")

results = []

print(f"\nEvaluating {len(df)} Hindi samples...\n")

for index, sample in df.iterrows():
    audio_path = sample["audio_path"]

    verbatim_reference = str(sample["verbatim"])
    normalized_reference = str(sample["normalized"])

    segments, info = model.transcribe(
        audio_path,
        language="hi",
        beam_size=5
    )

    prediction = " ".join(
        segment.text.strip() for segment in segments
    )

    verbatim_wer = wer(verbatim_reference, prediction)
    verbatim_cer = cer(verbatim_reference, prediction)

    normalized_wer = wer(normalized_reference, prediction)
    normalized_cer = cer(normalized_reference, prediction)

    results.append({
        "sample": index + 1,
        "verbatim_reference": verbatim_reference,
        "normalized_reference": normalized_reference,
        "prediction": prediction,
        "verbatim_wer": verbatim_wer,
        "verbatim_cer": verbatim_cer,
        "normalized_wer": normalized_wer,
        "normalized_cer": normalized_cer
    })

    print(
        f"Sample {index + 1:02d}/{len(df)} | "
        f"Verbatim WER: {verbatim_wer:.4f} | "
        f"Verbatim CER: {verbatim_cer:.4f}"
    )

results_df = pd.DataFrame(results)

output_path = "datasets/speech/hindi/asr_results.csv"

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

# Corpus-level metrics
verbatim_corpus_wer = wer(
    results_df["verbatim_reference"].tolist(),
    results_df["prediction"].tolist()
)

verbatim_corpus_cer = cer(
    results_df["verbatim_reference"].tolist(),
    results_df["prediction"].tolist()
)

normalized_corpus_wer = wer(
    results_df["normalized_reference"].tolist(),
    results_df["prediction"].tolist()
)

normalized_corpus_cer = cer(
    results_df["normalized_reference"].tolist(),
    results_df["prediction"].tolist()
)

print("\n========== HINDI ASR SUMMARY ==========")

print("Total Samples:", len(results_df))

print("\nAVERAGE SAMPLE METRICS")
print("Average Verbatim WER:", round(results_df["verbatim_wer"].mean(), 4))
print("Average Verbatim CER:", round(results_df["verbatim_cer"].mean(), 4))
print("Average Normalized WER:", round(results_df["normalized_wer"].mean(), 4))
print("Average Normalized CER:", round(results_df["normalized_cer"].mean(), 4))

print("\nCORPUS-LEVEL METRICS")
print("Verbatim Corpus WER:", round(verbatim_corpus_wer, 4))
print("Verbatim Corpus CER:", round(verbatim_corpus_cer, 4))
print("Normalized Corpus WER:", round(normalized_corpus_wer, 4))
print("Normalized Corpus CER:", round(normalized_corpus_cer, 4))

print("\nResults saved to:", output_path)
print("=======================================")
