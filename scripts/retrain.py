# retrain.py
import pandas as pd, numpy as np, torch, random, argparse
from pathlib import Path
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], truncation=True, padding="max_length",
                             max_length=self.max_len, return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()} | {"labels": torch.tensor(self.labels[idx])}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="balanced_news.csv")
    parser.add_argument("--output_dir", default="models/berturk_balanced")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    df = pd.read_csv(args.csv)
    # Ensure 'text' and 'label' columns
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df.text.tolist(), df.label.tolist(), test_size=0.15, random_state=42
    )
    tokenizer = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
    model = AutoModelForSequenceClassification.from_pretrained("dbmdz/bert-base-turkish-cased", num_labels=2)
    model.to(device)

    train_ds = TextDataset(train_texts, train_labels, tokenizer)
    val_ds   = TextDataset(val_texts, val_labels, tokenizer)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size)

    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1*total_steps), total_steps)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1 = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = loss_fn(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
        # Validation
        model.eval()
        preds, golds = [], []
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            golds.extend(batch["labels"].cpu().tolist())
        acc = accuracy_score(golds, preds)
        f1 = f1_score(golds, preds, average="macro")
        print(f"Epoch {epoch+1}: loss={total_loss/len(train_loader):.4f}, val_acc={acc:.4f}, macro_f1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            model.config.id2label = {0: "Gerçek", 1: "Sahte"}
            model.config.label2id = {"Gerçek": 0, "Sahte": 1}
            model.config.save_pretrained(out_dir)
    print(f"\nBest macro F1: {best_f1:.4f}")

if __name__ == "__main__":
    main()