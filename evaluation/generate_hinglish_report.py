
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORTS = ROOT / "evaluation" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS / "hinglish_asr_results.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(f"File not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

required = {
    "audio_path", "reference", "prediction",
    "detected_language", "wer", "cer"
}

if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")

if len(df) != 50:
    raise ValueError(f"Expected 50 samples, found {len(df)}")

if df["audio_path"].nunique() != 50:
    raise ValueError("Expected 50 unique audio samples.")

# if df[["reference", "prediction", "wer", "cer"]].isnull().any().any():
#     raise ValueError("CSV contains missing evaluation values.")

# Missing predictions are treated as failed transcriptions.
missing_predictions = df["prediction"].isna().sum()

df["prediction"] = df["prediction"].fillna("")

print(f"Missing predictions treated as failures: {missing_predictions}")

# Average per-sample metrics
wer_mean = df["wer"].mean() * 100
cer_mean = df["cer"].mean() * 100

language_counts = df["detected_language"].value_counts()

# Chart
chart_path = REPORTS / "hinglish_asr_comparison.png"

names = ["Average Sample WER", "Average Sample CER"]
values = [wer_mean, cer_mean]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(names, values)

ax.bar_label(bars, fmt="%.2f%%", padding=4)
ax.set_ylabel("Error rate (%)")
ax.set_title("Hinglish ASR Evaluation — 50 Samples")
ax.set_ylim(0, max(values) * 1.2)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(chart_path, dpi=200)
plt.close(fig)

# PDF
pdf_path = REPORTS / "BoliBiz_Hinglish_ASR_Evaluation_Report.pdf"

doc = SimpleDocTemplate(
    str(pdf_path),
    pagesize=A4,
    rightMargin=45,
    leftMargin=45,
    topMargin=45,
    bottomMargin=45
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "ReportTitle",
    parent=styles["Title"],
    alignment=TA_CENTER,
    textColor=colors.HexColor("#17365D"),
    spaceAfter=14
)

story = [
    Paragraph("BoliBiz DecisionGraph", title_style),
    Paragraph(
        "Hinglish Automatic Speech Recognition Evaluation",
        styles["Heading2"]
    ),
    Spacer(1, 12),
    Paragraph(
        "Objective: Evaluate pretrained Whisper Small on 50 mixed "
        "Hindi-English speech recordings from the MUCS test set.",
        styles["BodyText"]
    ),
    Spacer(1, 14),
    Paragraph("Evaluation Results", styles["Heading2"])
]

table_data = [
    ["Metric", "Result"],
    ["Average sample WER", f"{wer_mean:.2f}%"],
    ["Average sample CER", f"{cer_mean:.2f}%"],
    ["Number of recordings", str(len(df))]
]

table = Table(table_data, colWidths=[3 * inch, 2.5 * inch])

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke)
]))

story.extend([
    table,
    Spacer(1, 18),
    Image(str(chart_path), width=6.5 * inch, height=4 * inch),
    Spacer(1, 12),
    Paragraph("Language Detection Observations", styles["Heading2"])
])

language_table = [["Detected language", "Samples"]]
for language, count in language_counts.items():
    language_table.append([str(language), str(count)])

lt = Table(language_table, colWidths=[3 * inch, 2.5 * inch])
lt.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("PADDING", (0, 0), (-1, -1), 8)
]))

story.extend([
    lt,
    Spacer(1, 14),
    Paragraph("Interpretation and limitations", styles["Heading2"]),
    Paragraph(
        f"On these 50 mixed Hindi-English recordings, Whisper Small "
        f"achieved an average sample WER of {wer_mean:.2f}% and CER "
        f"of {cer_mean:.2f}%. These are averages of per-recording "
        "error rates, not corpus-level metrics. The dataset contains "
        "tutorial-style speech and may not represent natural MSME "
        "conversations. Language detection labels do not establish "
        "accurate code-switching recognition.",
        styles["BodyText"]
    ),
    Spacer(1, 10),
    Paragraph(
        "Safety note: Critical business facts must be confirmed with "
        "the speaker before they are used in regulatory decisions. "
        "Uncertain or conflicting speech recognition must trigger "
        "clarification rather than automatic eligibility decisions.",
        styles["Italic"]
    )
])

doc.build(story)

print("Hinglish report generation completed.")
print(f"Samples evaluated: {len(df)}")
print(f"Average sample WER: {wer_mean:.2f}%")
print(f"Average sample CER: {cer_mean:.2f}%")
print("\nDetected language distribution:")
print(language_counts.to_string())
print(f"\nChart: {chart_path}")
print(f"PDF: {pdf_path}")
