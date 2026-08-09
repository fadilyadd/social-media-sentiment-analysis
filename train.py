"""Train sentiment analysis model."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pandas as pd, numpy as np, pickle, os

TEXTS = [
    "I love this product amazing", "great quality fast shipping",
    "best purchase highly recommend", "wonderful experience",
    "fantastic deal exceeded expectations",
    "terrible broken useless", "worst purchase refunded",
    "horrible quality broken", "disappointed broken item",
    "awful service never again",
]
LABELS = [1]*5 + [0]*5

def train():
    X = TfidfVectorizer(max_features=500, ngram_range=(1,2)).fit_transform(TEXTS)
    y = LABELS
    model = LogisticRegression(max_iter=200).fit(X, y)
    
    os.makedirs("models", exist_ok=True)
    with open("models/sentiment_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Sentiment model trained.")

if __name__ == "__main__":
    train()
