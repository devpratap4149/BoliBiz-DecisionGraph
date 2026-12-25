from datasets import load_dataset
import pandas as pd
import soundfile as sf
import os

OUTPUT_DIR = "datasets/speech/hindi"
AUDIO_DIR = os.path.join(OUTPUT_DIR, "audio")

os.makedirs(AUDIO_DIR, exist_ok=True)

print("Loading IndicVoices Hindi dataset...")

dataset = load_dataset(
    "ai4bharat/IndicVoices",
    "hindi",
    split="valid",
    streaming=True
)

records = []
speaker_counts = {}
max_per_speaker = 5
max_samples = 50

for item in dataset:
    speaker = item["speaker_id"]

    if speaker_counts.get(speaker, 0) >= max_per_speaker:
        continue

    audio = item["audio_filepath"].get_all_samples()
    audio_array = audio.data.cpu().numpy().squeeze()

    filename = f"hindi_{len(records)+1:03d}.wav"
    filepath = os.path.join(AUDIO_DIR, filename)

    sf.write(filepath, audio_array, audio.sample_rate)

    records.append({
        "audio_path": filepath,
        "text": item["text"],
        "verbatim": item["verbatim"],
        "normalized": item["normalized"],
        "duration": item["duration"],
        "speaker_id": speaker,
        "scenario": item["scenario"],
        "district": item["district"],
        "state": item["state"]
    })

    speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1

    print(f"Downloaded {len(records)}/{max_samples}")

    if len(records) >= max_samples:
        break

df = pd.DataFrame(records)

df.to_csv(
    os.path.join(OUTPUT_DIR, "metadata.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("\nHindi download complete!")
print("Total audio samples:", len(records))
print("Unique speakers:", len(speaker_counts))