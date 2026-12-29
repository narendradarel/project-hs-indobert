import os, json, argparse
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# IndoBERT memakai checkpoint PyTorch lama. PyTorch >=2.6 default-nya
# weights_only=True, sehingga checkpoint lama gagal dimuat.
# Checkpoint ini berasal dari model Hugging Face yang dipercaya.
_torch_load = torch.load
def _load_legacy_checkpoint(*args, **kwargs):
    kwargs["weights_only"] = False
    return _torch_load(*args, **kwargs)
torch.load = _load_legacy_checkpoint

from datasets import Dataset
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
    f1_score, confusion_matrix, classification_report, ConfusionMatrixDisplay)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding, set_seed)

MODEL_NAME = "indolem/indobert-base-uncased"
FINAL_DIR = "model/indobert-hs-final"
NAMES = ["Non-Hate Speech", "Hate Speech"]

parser = argparse.ArgumentParser()
parser.add_argument("--cepat", action="store_true", help="uji alur: data kecil, 1 epoch")
parser.add_argument("--satu", action="store_true", help="hanya eksperimen E1")
cli = parser.parse_args()

GPU = torch.cuda.is_available()
print("Perangkat:", torch.cuda.get_device_name(0) if GPU else "CPU (training akan jauh lebih lama)")

REPORTS = "reports"
if cli.cepat:            # hasil uji dipisah agar tidak terbaca dashboard
    REPORTS, FINAL_DIR = f"{REPORTS}/uji", "model/uji"
os.makedirs(REPORTS, exist_ok=True)

frames = {n: pd.read_csv(f"data/processed/{n}.csv") for n in ["train", "valid", "test"]}
if cli.cepat:
    frames = {n: f.head(200) for n, f in frames.items()}
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def to_hf(frame):
    ds = Dataset.from_pandas(frame.rename(columns={"HS": "label"})[["text", "label"]],
                             preserve_index=False)
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=128),
                  batched=True, remove_columns=["text"])

train_ds, valid_ds, test_ds = (to_hf(frames[n]) for n in ["train", "valid", "test"])

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary",
                                                  zero_division=0)
    return {"accuracy": accuracy_score(labels, preds),
            "precision": p, "recall": r, "f1": f1}

EXPERIMENTS = [
    {"nama": "E1", "lr": 2e-5, "batch": 16, "epochs": 3},
    {"nama": "E2", "lr": 3e-5, "batch": 16, "epochs": 3},
    {"nama": "E3", "lr": 2e-5, "batch": 32, "epochs": 4},
]
if cli.satu or cli.cepat:
    EXPERIMENTS = EXPERIMENTS[:1]
if cli.cepat:
    EXPERIMENTS[0]["epochs"] = 1
log, best = [], None
for cfg in EXPERIMENTS:
    set_seed(42)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2,
        id2label={0: NAMES[0], 1: NAMES[1]},
        label2id={NAMES[0]: 0, NAMES[1]: 1},
        # Checkpoint IndoBERT lama perlu dimuat dengan mode kompatibilitas ini.
        weights_only=False)
    args = TrainingArguments(
        output_dir=f"results/{cfg['nama']}", learning_rate=cfg["lr"],
        num_train_epochs=cfg["epochs"],
        per_device_train_batch_size=cfg["batch"], per_device_eval_batch_size=32,
        weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
        save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="f1", greater_is_better=True,
        logging_steps=50, report_to="none", seed=42, fp16=GPU)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
        eval_dataset=valid_ds, processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics)
    trainer.train()
    score = trainer.evaluate()
    log.append({**cfg, **{k: score[f"eval_{k}"] for k in
                          ["accuracy", "precision", "recall", "f1"]}})
    pd.DataFrame(log).to_csv(f"{REPORTS}/experiments.csv", index=False)
    if best is None or score["eval_f1"] > best["f1"]:
        best = {"f1": score["eval_f1"], "cfg": cfg}
        trainer.save_model(FINAL_DIR)
        tokenizer.save_pretrained(FINAL_DIR)

# Test set dipakai SEKALI, hanya untuk model terbaik menurut validation
model = AutoModelForSequenceClassification.from_pretrained(FINAL_DIR, weights_only=False)
trainer = Trainer(model=model, processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    args=TrainingArguments(output_dir="results/test", report_to="none",
                           per_device_eval_batch_size=32))
out = trainer.predict(test_ds)
y_true = out.label_ids
probs = torch.softmax(torch.tensor(out.predictions), dim=1).numpy()
y_pred = probs.argmax(axis=1)

p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                              zero_division=0)
metrics = {"accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(p), "recall": float(r), "f1": float(f1),
    "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    "n_test": int(len(y_true)), "model_name": MODEL_NAME,
    "best_config": best["cfg"], "max_length": 128, "seed": 42}
with open(f"{REPORTS}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

report = classification_report(y_true, y_pred, labels=[0, 1], target_names=NAMES,
                               output_dict=True, zero_division=0)
pd.DataFrame(report).T.to_csv(f"{REPORTS}/classification_report.csv")

pred_df = frames["test"][["id", "text", "HS"]].rename(columns={"HS": "y_true"})
pred_df["y_pred"] = y_pred
pred_df["prob_hs"] = probs[:, 1]
pred_df.to_csv(f"{REPORTS}/test_predictions.csv", index=False)

ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=[0, 1],
                                        display_labels=NAMES, cmap="Blues")
plt.tight_layout(); plt.savefig(f"{REPORTS}/confusion_matrix.png", dpi=150); plt.close()

print("\nSELESAI. Model:", FINAL_DIR, "| Laporan:", REPORTS)
