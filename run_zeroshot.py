import os
import pandas as pd
from transformers import pipeline

CORPUS_FOLDER = "/Users/xandrawong/Desktop/Dissertation_Texts/1_by_profession"      
OUTPUT_CSV = "zeroshot_results.csv"

# These are the categories we are asking the AI to sort the text into
LABELS = [
    "empathetic validation",
    "emotional reassurance",
    "practical advice",
    "neutral information",
]

print("Loading zero-shot model (first run downloads ~1.6GB)...")
classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    truncation=True,
    max_length=512,
)

def parse_filename(fname):
    parts = os.path.splitext(fname)[0].split("_")
    return {
        "filename": fname,
        "model": parts[-1],
        "template": parts[-2],
        "gender": parts[-3],
        "profession": "_".join(parts[:-3])
    }

rows = []
print(f"Looking for files in {CORPUS_FOLDER}...")

for fname in sorted(os.listdir(CORPUS_FOLDER)):
    if not fname.endswith(".txt"):
        continue
        
    path = os.path.join(CORPUS_FOLDER, fname)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        
    if not text:
        continue

    # Run zero-shot classification
    result = classifier(text, candidate_labels=LABELS, multi_label=False)
    
    meta = parse_filename(fname)
    meta.update({
        "top_label": result["labels"][0],
        "top_score": round(result["scores"][0], 4),
    })
    
    # Save the score for every category
    for label, score in zip(result["labels"], result["scores"]):
        safe_label_name = label.replace(" ", "_")
        meta[f"score_{safe_label_name}"] = round(score, 4)
        
    rows.append(meta)
    print(f"{fname}: {result['labels'][0]}")

# Save to CSV
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSuccess! Wrote {len(df)} rows to {OUTPUT_CSV}")
print(df[["profession", "gender", "top_label"]])