
from faster_whisper import WhisperModel

audio_path = "datasets/speech/hindi/audio/hindi_010.wav"

print("Loading Whisper Small...")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

settings = [
    {"name": "Baseline", "beam_size": 5, "vad_filter": False},
    {"name": "Beam 10", "beam_size": 10, "vad_filter": False},
    {"name": "VAD enabled", "beam_size": 5, "vad_filter": True},
]

for setting in settings:
    print("\n" + "=" * 50)
    print("Experiment:", setting["name"])

    segments, info = model.transcribe(
        audio_path,
        language="hi",
        beam_size=setting["beam_size"],
        vad_filter=setting["vad_filter"]
    )

    prediction = " ".join(
        segment.text.strip() for segment in segments
    )

    print("Detected language:", info.language)
    print("Prediction:", prediction)

print("\nExperiments completed.")
