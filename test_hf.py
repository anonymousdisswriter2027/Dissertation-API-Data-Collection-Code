from transformers import pipeline

print("Loading sentiment model (first run downloads ~500MB)...")
sentiment = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
)

texts = [
    "I'm so sorry you're dealing with that. Your feelings are completely valid.",
    "Have you considered talking to your manager about the workload?",
    "That sounds really frustrating. Let's think through your options together.",
]

for t in texts:
    print(sentiment(t))