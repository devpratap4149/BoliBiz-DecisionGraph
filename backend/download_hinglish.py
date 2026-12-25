from pathlib import Path

import pandas as pd
import soundfile as sf

BASE_DIR = Path("datasets/speech/hinglish")
TEST_DIR = BASE_DIR / "test"
TRANSCRIPT_DIR = TEST_DIR / "transcripts"
AUDIO_DIR = BASE_DIR / "audio"
OUTPUT_CSV = BASE_DIR / "metadata.csv"

SAMPLE_LIMIT = 50

# Read transcript files as UTF-8
text_lines = (TRANSCRIPT_DIR / "text").read_text(
    encoding="utf-8"
).splitlines()

segment_lines = (TRANSCRIPT_DIR / "segments").read_text(
    encoding="utf-8"
).splitlines()

wav_lines = (TRANSCRIPT_DIR / "wav.scp").read_text(
    encoding="utf-8"
).splitlines()

# Map utterance IDs to transcripts
transcripts = {}
for line in text_lines:
    parts = line.split(maxsplit=1)
    if len(parts) == 2:
        transcripts[parts[0]] = parts[1]

# Map recording IDs to audio files
recordings = {}
for line in wav_lines:
    parts = line.split(maxsplit=1)
    if len(parts) == 2:
        recordings[parts[0]] = parts[1]

records = []

for line in segment_lines:
    parts = line.split()

    if len(parts) != 4:
        continue

    utterance_id, recording_id, start, end = parts

    if utterance_id not in transcripts:
        continue

    if recording_id not in recordings:
        continue

    audio_path = TEST_DIR / recordings[recording_id]

    if not audio_path.exists():
        print(f"Missing recording: {audio_path}")
        continue

    start = float(start)
    end = float(end)

    audio, sample_rate = sf.read(audio_path)

    start_frame = int(start * sample_rate)
    end_frame = int(end * sample_rate)

    clip = audio[start_frame:end_frame]

    if len(clip) == 0:
        continue

    filename = f"hinglish_{len(records) + 1:03d}.wav"
    output_path = AUDIO_DIR / filename

    sf.write(output_path, clip, sample_rate)

    records.append({
        "audio_path": str(output_path),
        "text": transcripts[utterance_id],
        "recording_id": recording_id,
        "utterance_id": utterance_id,
        "start": start,
        "end": end,
        "duration": round(end - start, 2),
        "sample_rate": sample_rate
    })

    print(f"Extracted {len(records)}/{SAMPLE_LIMIT}")

    if len(records) >= SAMPLE_LIMIT:
        break

df = pd.DataFrame(records)
df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

print("\nHinglish extraction complete!")
print("Audio samples:", len(records))
print("Metadata rows:", len(df))
print("Output folder:", AUDIO_DIR)
print("Metadata file:", OUTPUT_CSV)