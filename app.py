from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re
import os

app = FastAPI(title="Sentiment Analysis API")

# Load model and vectorizer at startup
MODEL_PATH = "best_sentiment_model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise RuntimeError("Model or vectorizer file not found. Please train and export them first.")

model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)

# Minimal clean_text function (no nltk dependency)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

class TextRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    sentiment: str

@app.post("/predict", response_model=PredictionResponse)
def predict_sentiment(request: TextRequest):
    clean = clean_text(request.text)
    vec = tfidf.transform([clean])
    pred = model.predict(vec)[0]
    return {"sentiment": pred}

@app.get("/")
def root():
    return {"message": "Welcome to the Sentiment Analysis API! Use /predict endpoint with POST."}
