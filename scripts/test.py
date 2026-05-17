# quick_diagnosis.py
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

MODEL_DIR = "models/best_model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

tests = [
    "asdfgh zxcvbn qwerty",           # gibberish
    "aaaaaaaaaaaaaaaaaaaaaa",          # nonsense
    "Cumhurbaşkanı açıklama yaptı.",   # neutral real-sounding
    "Uzaylılar Ankara'ya indi.",       # obvious fake
]

for t in tests:
    inputs = tokenizer(t, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)
    print(f"{t[:40]:<40} → {probs.tolist()}")