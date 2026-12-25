
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    Table, TableStyle
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
REPORTS = ROOT / "evaluation" / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

CSV_PATH = RESULTS / "hindi_asr_final_benchmark.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Benchmark CSV not found: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

# Select corpus-level metrics against verbatim references
data = df[df["Reference"] == "Verbatim"].copy()

if set(data["Model"]) != {"Whisper Small", "IndicConformer"}:
    raise ValueError("Expected Whisper Small and IndicConformer results.")

data = data.set_index("Model").loc[
    ["Whisper Small", "IndicConformer"]
].reset_index()

# Create comparison chart
chart_path = REPORTS / "hindi_asr_comparison.png"

metrics = ["Corpus WER (%)", "Corpus CER (%)"]
labels = ["Whisper Small", "IndicConformer"]

x = range(len(metrics))
width = 0.34

fig, ax = plt.subplots(figsize=(9, 5))

whisper_values = data.iloc[0][metrics].astype(float).tolist()
indic_values = data.iloc[1][metrics].astype(float).tolist()

ax.bar(
    [i - width / 2 for i in x],
    whisper_values,
    width,
    label="Whisper Small"
)

ax.bar(
    [i + width / 2 for i in x],
    indic_values,
    width,
    label="IndicConformer"
)

ax.set_ylabel("Error rate (%)")
ax.set_title("Hindi ASR Benchmark — 50 Paired Samples")
ax.set_xticks(list(x))
ax.set_xticklabels(["Word Error Rate", "Character Error Rate"])
ax.legend()
ax.grid(axis="y", alpha=0.25)

for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", padding=3)

fig.tight_layout()
fig.savefig(chart_path, dpi=200)
plt.close(fig)

# Prepare PDF
pdf_path = REPORTS / "BoliBiz_Hindi_ASR_Evaluation_Report.pdf"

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

story = []

story.append(Paragraph(
    "BoliBiz DecisionGraph",
    title_style
))

story.append(Paragraph(
    "Hindi Automatic Speech Recognition Evaluation",
    styles["Heading2"]
))

story.append(Spacer(1, 12))

story.append(Paragraph(
    "Objective: Compare pretrained Whisper Small and IndicConformer "
    "on the same 50 Hindi audio recordings using paired reference transcripts.",
    styles["BodyText"]
))

story.append(Spacer(1, 12))

story.append(Paragraph(
    "Benchmark Results — Verbatim References",
    styles["Heading2"]
))

table_data = [
    ["Metric", "Whisper Small", "IndicConformer"],
    ["Corpus WER (%)",
     f"{whisper_values[0]:.2f}",
     f"{indic_values[0]:.2f}"],
    ["Corpus CER (%)",
     f"{whisper_values[1]:.2f}",
     f"{indic_values[1]:.2f}"]
]

table = Table(table_data, colWidths=[2.5 * inch, 1.5 * inch, 1.5 * inch])

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ("PADDING", (0, 0), (-1, -1), 8),
    ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
]))

story.append(table)
story.append(Spacer(1, 18))

story.append(Image(str(chart_path), width=6.5 * inch, height=3.6 * inch))

story.append(Spacer(1, 12))

story.append(Paragraph(
    "Interpretation",
    styles["Heading2"]
))

story.append(Paragraph(
    f"On this test set, IndicConformer achieved a corpus WER of "
    f"{indic_values[0]:.2f}% and corpus CER of {indic_values[1]:.2f}%, "
    f"compared with {whisper_values[0]:.2f}% WER and "
    f"{whisper_values[1]:.2f}% CER for Whisper Small.",
    styles["BodyText"]
))

story.append(Spacer(1, 10))

story.append(Paragraph(
    "Limitations and safety",
    styles["Heading2"]
))

story.append(Paragraph(
    "This is a 50-sample evaluation, not evidence of performance across "
    "all Hindi speakers or real-world MSME conversations. Both systems "
    "were evaluated using pretrained models; no training or fine-tuning "
    "was performed in this benchmark. ASR output must not independently "
    "determine regulatory eligibility. BoliBiz should confirm critical "
    "business facts with users and request clarification when recognition "
    "is uncertain.",
    styles["BodyText"]
))

story.append(Spacer(1, 12))

story.append(Paragraph(
    "Evaluation scope: 50 paired Hindi recordings. Metrics are corpus-level "
    "WER and CER against verbatim reference transcripts.",
    styles["Italic"]
))

doc.build(story)

print("Report generation completed.")
print(f"Chart: {chart_path}")
print(f"PDF:   {pdf_path}")
