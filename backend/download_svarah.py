from datasets import load_dataset
import pandas as pd
import soundfile as sf
import os

OUTPUT_DIR = "datasets/speech/english"
AUDIO_DIR = os.path.join(OUTPUT_DIR, "audio")

os.makedirs(AUDIO_DIR, exist_ok=True)

print("Loading Svarah dataset...")

dataset = load_dataset(
    "ai4bharat/Svarah",
    split="test",
    streaming=True
)

records = []
max_samples = 50

for item in dataset:
    audio = item["audio_filepath"].get_all_samples()
    audio_array = audio.data.cpu().numpy().squeeze()

    filename = f"svarah_{len(records)+1:03d}.wav"
    filepath = os.path.join(AUDIO_DIR, filename)

    sf.write(filepath, audio_array, audio.sample_rate)

    records.append({
        "audio_path": filepath,
        "text": item["text"],
        "duration": item["duration"],
        "gender": item["gender"],
        "age_group": item["age-group"],
        "primary_language": item["primary_language"],
        "state": item["native_place_state"],
        "district": item["native_place_district"]
    })

    print(f"Downloaded {len(records)}/{max_samples}")

    if len(records) >= max_samples:
        break

df = pd.DataFrame(records)

df.to_csv(
    os.path.join(OUTPUT_DIR, "metadata.csv"),
    index=False,
    encoding="utf-8-sig"
)

print("Download complete!")
print(f"Total audio samples: {len(records)}")