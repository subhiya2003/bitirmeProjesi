

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from turkish_fake_news.config import Paths, TrainConfig, find_project_root
from turkish_fake_news.data import (
    load_turkish_fake_news_dataset,
    preprocess_texts,
    stratified_split,
)


# ─────────────────────────────────────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(torch.nn.Module):
    """
    Focal loss: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    gamma=2 is the standard value from the original paper.
    Combines class-weighting AND hard-example mining in one loss.
    """
    def __init__(self, weight: torch.Tensor, gamma: float = 2.0, label_smoothing: float = 0.1):
        super().__init__()
        self.weight          = weight
        self.gamma           = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Smooth labels
        n_classes = logits.size(-1)
        smooth_targets = torch.zeros_like(logits).scatter_(
            1, targets.unsqueeze(1), 1.0
        )
        smooth_targets = smooth_targets * (1 - self.label_smoothing) + \
                         self.label_smoothing / n_classes

        log_probs = F.log_softmax(logits, dim=-1)
        probs     = log_probs.exp()

        # Per-class focal weight: (1 - p_t)^gamma
        p_t = (probs * F.one_hot(targets, n_classes)).sum(-1)
        focal_weight = (1 - p_t) ** self.gamma

        # Cross entropy with smooth labels
        ce = -(smooth_targets * log_probs).sum(-1)

        # Class weight for each sample
        sample_weight = self.weight[targets]

        loss = (focal_weight * ce * sample_weight).mean()
        return loss


# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_length: int):
        self.texts      = df["text"].tolist()
        self.labels     = df["label"].astype(int).tolist()
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def eval_loop(model, loader, device, split_name: str = "val"):
    model.eval()
    ys, preds, fake_probs = [], [], []

    for batch in loader:
        batch  = {k: v.to(device) for k, v in batch.items()}
        logits = model(
            input_ids      = batch["input_ids"],
            attention_mask = batch.get("attention_mask"),
        ).logits
        probs = torch.softmax(logits, dim=-1)
        preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
        fake_probs.extend(probs[:, 1].cpu().tolist())
        ys.extend(batch["labels"].cpu().tolist())

    acc     = float(accuracy_score(ys, preds))
    macro_f1 = float(f1_score(ys, preds, average="macro"))
    report  = classification_report(ys, preds, target_names=["Gerçek", "Sahte"])

    # Prediction distribution — key diagnostic for collapsed models
    fake_pred_count = sum(p == 1 for p in preds)
    real_pred_count = sum(p == 0 for p in preds)
    avg_fake_prob   = float(np.mean(fake_probs))
    print(f"  [{split_name}] pred distribution → Gerçek:{real_pred_count}  Sahte:{fake_pred_count}  "
          f"avg_fake_prob={avg_fake_prob:.4f}")

    if avg_fake_prob < 0.05:
        print(f"  [WARN] Model is COLLAPSED — predicting almost everything as Gerçek. "
              f"Check dataset balance and loss.")

    return {"accuracy": acc, "f1": macro_f1, "report": report, "avg_fake_prob": avg_fake_prob}


def print_token_length_stats(df, tokenizer, max_length: int):
    """Show what % of texts are truncated — helps set max_length correctly."""
    lengths = [len(tokenizer.encode(t, truncation=False)) for t in df["text"].tolist()[:200]]
    lengths = np.array(lengths)
    p50, p90, p95, p99 = np.percentile(lengths, [50, 90, 95, 99])
    truncated = (lengths > max_length).mean() * 100
    print(f"[token lengths] p50={p50:.0f}  p90={p90:.0f}  p95={p95:.0f}  p99={p99:.0f}")
    print(f"[token lengths] {truncated:.1f}% of sampled texts exceed max_length={max_length}")
    if truncated > 20:
        print(f"[WARN] >20% truncation — consider increasing --max_length")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir",          type=str,   default=str(Path("models") / "best_model"))
    parser.add_argument("--max_length",           type=int,   default=256)
    parser.add_argument("--batch_size",           type=int,   default=16)
    parser.add_argument("--grad_accum_steps",     type=int,   default=2,   help="Effective batch = batch_size × grad_accum_steps")
    parser.add_argument("--epochs",               type=int,   default=6)
    parser.add_argument("--lr",                   type=float, default=2e-5)  # lower than before
    parser.add_argument("--warmup_ratio",         type=float, default=0.15)  # longer warmup
    parser.add_argument("--focal_gamma",          type=float, default=2.0)
    parser.add_argument("--label_smoothing",      type=float, default=0.1)
    parser.add_argument("--early_stopping_patience", type=int, default=2)
    parser.add_argument("--seed",                 type=int,   default=42)
    parser.add_argument("--model_name",           type=str,   default="dbmdz/bert-base-turkish-cased")
    args = parser.parse_args()

    # ── Reproducibility ───────────────────────────────────────────
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    # ── Data ──────────────────────────────────────────────────────
    root  = find_project_root()
    paths = Paths(project_root=root)
    df    = preprocess_texts(load_turkish_fake_news_dataset(paths.dataset_clean))
    split = stratified_split(df, seed=args.seed)

    # ── Dataset balance check (CRITICAL) ─────────────────────────
    counts = df["label"].value_counts().sort_index()
    total  = len(df)
    print(f"\n[data] Total samples: {total}")
    print(f"[data] label=0 (Gerçek): {counts.get(0, 0)}  ({counts.get(0,0)/total*100:.1f}%)")
    print(f"[data] label=1 (Sahte):  {counts.get(1, 0)}  ({counts.get(1,0)/total*100:.1f}%)")
    print(f"[data] train={len(split.train)}  val={len(split.val)}  test={len(split.test)}")

    ratio = counts.max() / counts.min()
    if ratio > 2.0:
        print(f"\n[CRITICAL] Severe imbalance ({ratio:.1f}x)! Focal loss will compensate but you "
              f"should rebuild the dataset with build_balanced_dataset.py first.\n")
    elif ratio > 1.5:
        print(f"[WARN] Mild imbalance ({ratio:.1f}x) — focal loss + class weights will handle this.")

    # ── Token length diagnostics ──────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    print_token_length_stats(df, tokenizer, args.max_length)

    # ── Model ─────────────────────────────────────────────────────
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    )
    model.to(device)

    # ── Class weights ─────────────────────────────────────────────
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=split.train["label"].astype(int).tolist(),
    )
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    print(f"[weights] class_weights={class_weights}  (larger = more emphasis on that class)")

    # ── Dataloaders ───────────────────────────────────────────────
    train_ds     = TextDataset(split.train, tokenizer, args.max_length)
    val_ds       = TextDataset(split.val,   tokenizer, args.max_length)
    test_ds      = TextDataset(split.test,  tokenizer, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # ── Optimizer + scheduler ─────────────────────────────────────
    optimizer    = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps  = (len(train_loader) // args.grad_accum_steps) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[sched] total_steps={total_steps}  warmup_steps={warmup_steps}  "
          f"effective_batch={args.batch_size * args.grad_accum_steps}")

    # ── Loss function ─────────────────────────────────────────────
    loss_fn = FocalLoss(
        weight          = weights_tensor,
        gamma           = args.focal_gamma,
        label_smoothing = args.label_smoothing,
    )
    print(f"[loss] FocalLoss(gamma={args.focal_gamma}, label_smoothing={args.label_smoothing})")

    # ── Training loop ─────────────────────────────────────────────
    best_f1      = -1.0
    no_improve   = 0
    out_dir      = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []

    for epoch in range(args.epochs):
        model.train()
        total_loss  = 0.0
        step_count  = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}")
        for batch_idx, batch in enumerate(pbar):
            batch  = {k: v.to(device) for k, v in batch.items()}
            logits = model(
                input_ids      = batch["input_ids"],
                attention_mask = batch["attention_mask"],
            ).logits

            loss = loss_fn(logits, batch["labels"]) / args.grad_accum_steps
            loss.backward()

            if (batch_idx + 1) % args.grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step_count += 1

            total_loss += loss.item() * args.grad_accum_steps
            pbar.set_postfix(loss=f"{loss.item() * args.grad_accum_steps:.4f}")

        avg_loss = total_loss / len(train_loader)
        metrics  = eval_loop(model, val_loader, device, split_name="val")

        print(f"\n[epoch {epoch+1}] avg_loss={avg_loss:.4f}  "
              f"acc={metrics['accuracy']:.4f}  macro_f1={metrics['f1']:.4f}")
        print(metrics["report"])

        history.append({
            "epoch":         epoch + 1,
            "avg_loss":      avg_loss,
            "val_accuracy":  metrics["accuracy"],
            "val_macro_f1":  metrics["f1"],
            "avg_fake_prob": metrics["avg_fake_prob"],
        })

        if metrics["f1"] > best_f1:
            best_f1    = metrics["f1"]
            no_improve = 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            model.config.id2label = {0: "Gerçek", 1: "Sahte"}
            model.config.label2id = {"Gerçek": 0, "Sahte": 1}
            model.config.save_pretrained(out_dir)
            print(f"[save] ✓ Best model (macro_f1={best_f1:.4f}) → {out_dir}")
        else:
            no_improve += 1
            print(f"[early stop] No improvement for {no_improve} epoch(s) (patience={args.early_stopping_patience})")
            if no_improve >= args.early_stopping_patience:
                print(f"[early stop] Stopping at epoch {epoch+1}.")
                break

    # ── Save training history ─────────────────────────────────────
    hist_path = out_dir / "training_history.csv"
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"\n[history] Saved → {hist_path}")

    # ── Final test evaluation ─────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL TEST SET EVALUATION (best saved model)")
    print("="*60)
    # Reload best model for test eval
    from transformers import AutoModelForSequenceClassification as AMSC
    best_model = AMSC.from_pretrained(out_dir).to(device)
    test_metrics = eval_loop(best_model, test_loader, device, split_name="test")
    print(f"Test accuracy:  {test_metrics['accuracy']:.4f}")
    print(f"Test macro F1:  {test_metrics['f1']:.4f}")
    print(test_metrics["report"])

    # Save test results
    test_result_path = out_dir / "test_results.txt"
    with open(test_result_path, "w", encoding="utf-8") as f:
        f.write(f"Test accuracy: {test_metrics['accuracy']:.4f}\n")
        f.write(f"Test macro F1: {test_metrics['f1']:.4f}\n\n")
        f.write(test_metrics["report"])
    print(f"[test] Results saved → {test_result_path}")

    print(f"\n[done] Best val macro F1: {best_f1:.4f}")
    print(f"[done] Model saved at:    {out_dir}")

    # ── Quick sanity check on a few examples ─────────────────────
    print("\n" + "="*60)
    print("QUICK SANITY CHECK")
    print("="*60)
    test_texts = [
        "Gizli hükümet belgelerine göre uzaylılarla yıllardır iletişim halindeyiz. Bu bilgi halktan saklanıyor.",
        "Türkiye, Asya ile Avrupa'yı birbirine bağlayan stratejik bir konumda yer almaktadır.",
        "Dünya Sağlık Örgütü aşıların içine kısırlığa yol açan bir madde koyduğunu itiraf etti!",
        "İstanbul, nüfusu 15 milyonu aşan Türkiye'nin en kalabalık şehridir.",
    ]
    expected = ["FAKE", "REAL", "FAKE", "REAL"]
    best_model.eval()
    best_tokenizer = AutoTokenizer.from_pretrained(out_dir)
    for text, exp in zip(test_texts, expected):
        enc    = best_tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length).to(device)
        with torch.no_grad():
            logits = best_model(**enc).logits
        probs      = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        pred_label = "FAKE" if probs[1] > 0.5 else "REAL"
        ok         = "✓" if pred_label == exp else "✗ WRONG"
        print(f"  [{ok}] fake_prob={probs[1]:.3f}  expected={exp}  → {text[:60]}...")


if __name__ == "__main__":
    main()