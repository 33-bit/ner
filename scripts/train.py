"""Single training entry point for all configured experiments."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

# Allow `python3 scripts/train.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import (
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

from data.dataset import load_conll_dataset
from models.token_classifier import TokenClassifier
from models.crf_classifier import CRFTokenClassifier
from scripts.training_args_compat import build_trainer, build_training_arguments


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(cfg, num_labels):
    m = cfg["model"]
    if m["decoder"] == "crf":
        return CRFTokenClassifier(
            backbone=m["backbone"],
            num_labels=num_labels,
            dropout=m.get("dropout", 0.1),
        )
    loss_cfg = cfg["loss"]
    return TokenClassifier(
        backbone=m["backbone"],
        num_labels=num_labels,
        dropout=m.get("dropout", 0.1),
        loss_type=loss_cfg["type"],
        focal_gamma=loss_cfg.get("focal_gamma", 2.0),
        focal_alpha=loss_cfg.get("focal_alpha"),
    )


def make_compute_metrics(id2label, is_crf):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        # preds: (B, T) already argmaxed (softmax) or decoded (crf), both via preprocess_logits
        pred_labels, true_labels = [], []
        for p_row, l_row in zip(preds, labels):
            p_seq, t_seq = [], []
            for p, l in zip(p_row, l_row):
                if l == -100:
                    continue
                t_seq.append(id2label[int(l)])
                # CRF may emit -100 in padded positions but those align with label==-100
                p_seq.append(id2label[int(p)] if int(p) != -100 else "O")
            pred_labels.append(p_seq)
            true_labels.append(t_seq)

        out = {
            "f1": f1_score(true_labels, pred_labels),
            "precision": precision_score(true_labels, pred_labels),
            "recall": recall_score(true_labels, pred_labels),
        }
        report = classification_report(true_labels, pred_labels, output_dict=True, zero_division=0)
        for ent in ["PER", "LOC", "ORG", "MISC"]:
            if ent in report:
                out[f"f1_{ent}"] = report[ent]["f1-score"]
        return out
    return compute_metrics


def preprocess_logits_for_metrics_softmax(logits, labels):
    # logits: (B, T, C) -> (B, T)
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def preprocess_logits_for_metrics_crf(logits, labels):
    # CRF logits are already decoded indices (B, T) int; return as-is
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["training"].get("seed", 42)
    set_seed(seed)

    # Data
    ds, tokenizer, meta = load_conll_dataset(
        backbone=cfg["model"]["backbone"],
        max_seq_length=cfg["data"]["max_seq_length"],
        encoding=cfg["data"].get("encoding", "bio"),
    )
    num_labels = len(meta["labels"])
    id2label = meta["id2label"]

    # Update config's num_labels if mismatched (BIOES=17, BIO=9)
    cfg["model"]["num_labels"] = num_labels

    # Model
    is_crf = cfg["model"]["decoder"] == "crf"
    model = build_model(cfg, num_labels)

    # Collator
    collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True)

    # Training
    out_dir = cfg["logging"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    wandb_project = cfg["logging"].get("wandb_project")
    report_to = ["wandb"] if wandb_project and os.environ.get("WANDB_DISABLED", "").lower() != "true" else "none"
    if wandb_project:
        os.environ.setdefault("WANDB_PROJECT", wandb_project)

    t = cfg["training"]
    use_fp16 = t.get("fp16", False) and torch.cuda.is_available()
    training_args = build_training_arguments(
        TrainingArguments,
        output_dir=out_dir,
        num_train_epochs=t["max_epochs"],
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        learning_rate=float(t["learning_rate"]),
        weight_decay=t.get("weight_decay", 0.01),
        warmup_ratio=t.get("warmup_ratio", 0.1),
        fp16=use_fp16,
        eval_strategy=t.get("eval_strategy", "epoch"),
        save_strategy=t.get("eval_strategy", "epoch"),
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        report_to=report_to,
        run_name=cfg["logging"].get("wandb_run_name", cfg["experiment_name"]),
        seed=seed,
        remove_unused_columns=False,
        save_safetensors=False,
    )

    preprocess_fn = preprocess_logits_for_metrics_crf if is_crf else preprocess_logits_for_metrics_softmax

    trainer = build_trainer(
        Trainer,
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collator,
        tokenizer=tokenizer,
        compute_metrics=make_compute_metrics(id2label, is_crf),
        preprocess_logits_for_metrics=preprocess_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=t.get("early_stopping_patience", 3))],
    )

    trainer.train()

    # Test eval
    test_metrics = trainer.evaluate(eval_dataset=ds["test"], metric_key_prefix="test")
    with open(os.path.join(out_dir, "test_results.json"), "w") as f:
        json.dump({k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                   for k, v in test_metrics.items()}, f, indent=2)

    # Save model + tokenizer
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    with open(os.path.join(out_dir, "label_map.json"), "w") as f:
        json.dump({"labels": meta["labels"], "id2label": {int(k): v for k, v in id2label.items()}}, f, indent=2)
    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # Close the wandb run so it doesn't stay "running" across configs (Colab shares
    # a persistent wandb-core service, so process exit alone won't finish the run).
    if report_to == ["wandb"]:
        try:
            import wandb
            if wandb.run is not None:
                wandb.finish()
        except ImportError:
            pass

    print(f"[train] done. results in {out_dir}")


if __name__ == "__main__":
    main()
