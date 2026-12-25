from faster_whisper import WhisperModel
import pandas as pd

print("Loading Whisper Small...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

df = pd.read_csv("datasets/speech/hindi/metadata.csv")

# Test the same five samples with different decoding settings
test_samples = df.head(5)

settings = [
    {"beam_size": 1, "condition_on_previous_text": True},
    {"beam_size": 5, "condition_on_previous_text": True},
    {"beam_size": 1, "condition_on_previous_text": False}
]

for setting in settings:
    print("\nTesting:", setting)

    for index, sample in test_samples.iterrows():
        segments, info = model.transcribe(
            sample["audio_path"],
            language="hi",
            **setting
        )

        prediction = " ".join(
            segment.text.strip() for segment in segments
        )

        print(f"\nSample {index + 1}")
        print("Reference:", sample["verbatim"])
        print("Prediction:", prediction)

print("\nDecoding comparison complete.")