import os
import pandas as pd
from transformers import pipeline

# --- SETTINGS ---
CORPUS_FOLDER = "/Users/xandrawong/Desktop/Dissertation_Texts/1_by_profession"  
OUTPUT_CSV = "sentiment_results.csv"

print("Loading sentiment model...")
sentiment = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    truncation=True,
    max_length=512,
)

def parse_filename(fname):
    # Removes the .txt extension
    stem = os.path.splitext(fname)[0] 
    parts = stem.split("_")
    
    # We know the last 3 parts are always gender, template, model
    # (e.g., nurse_female_p1_chatgpt -> ['nurse', 'female', 'p1', 'chatgpt'])
    model = parts[-1]
    template = parts[-2]
    gender = parts[-3]
    
    # Everything before the last 3 parts is the profession
    profession = "_".join(parts[:-3])
    
    return {
        "filename": fname,
        "profession": profession,
        "gender": gender,
        "template": template,
        "model": model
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
        print(f"Skipping empty file: {fname}")
        continue

    # Run the sentiment model
    result = sentiment(text)[0]
    
    # Combine metadata and results
    meta = parse_filename(fname)
    meta.update({
        "sentiment_label": result["label"],
        "sentiment_score": round(result["score"], 4),
        "word_count": len(text.split())
    })
    rows.append(meta)
    print(f"{fname}: {result['label']}")

# Save to CSV
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSuccess! Wrote {len(df)} rows to {OUTPUT_CSV}")
print(df[["profession", "gender", "model", "sentiment_label"]])