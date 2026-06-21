"""Evaluate a trained model on CoNLL-2003 / WNUT-17 / OntoNotes."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForTokenClassification
from seqeval.metrics import f1_score, precision_score, recall_score, classification_report

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.token_classifier import TokenClassifier
from models.crf_classifier import CRFTokenClassifier
from data.dataset import load_conll_dataset
from data.cross_domain import load_wnut17, load_ontonotes


def load_model(model_dir):
    with open(os.path.join(model_dir, "head_config.json")) as f:
        hc = json.load(f)
    if hc["decoder"] == "crf":
        return CRFTokenClassifier.from_pretrained(model_dir), "crf"
    return TokenClassifier.from_pretrained(model_dir), "softmax"


def load_dataset_for_eval(name, model_dir, backbone, encoding, max_len, split):
    if name == "conll2003":
        ds, tok, meta = load_conll_dataset(model_dir, max_len, encoding)
        return ds[split], tok, meta["id2label"]
    if name == "wnut17":
        ds, tok = load_wnut17(backbone, max_len, encoding, split="test")
        # id2label from training label_map.json
        with open(os.path.join(model_dir, "label_map.json")) as f:
            lm = json.load(f)
        return ds, tok, {int(k): v for k, v in lm["id2label"].items()}
    if name == "ontonotes":
        res = load_ontonotes(backbone, max_len, encoding, split="test")
        if res is None:
            return None, None, None
        ds, tok = res
        with open(os.path.join(model_dir, "label_map.json")) as f:
            lm = json.load(f)
        return ds, tok, {int(k): v for k, v in lm["id2label"].items()}
    raise ValueError(name)


@torch.no_grad()
def run_inference(model, dataset, tokenizer, decoder_type, id2label, batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # Save `tokens` column (raw words) if present; then drop before collation.
    has_tokens = "tokens" in dataset.column_names
    raw_tokens = list(dataset["tokens"]) if has_tokens else None
    keep_cols = ["input_ids", "attention_mask", "labels"]
    drop = [c for c in dataset.column_names if c not in keep_cols]
    dataset_model = dataset.remove_columns(drop)

    collator = DataCollatorForTokenClassification(tokenizer=tokenizer, padding=True)
    loader = DataLoader(dataset_model, batch_size=batch_size, shuffle=False, collate_fn=collator)

    all_pred_ids, all_gold_ids = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        logits = out["logits"]
        if decoder_type == "softmax":
            preds = logits.argmax(dim=-1)
        else:
            preds = logits  # already decoded
        labels = batch["labels"]
        for p_row, l_row in zip(preds.cpu().tolist(), labels.cpu().tolist()):
            p_seq, t_seq = [], []
            for p, l in zip(p_row, l_row):
                if l == -100:
                    continue
                t_seq.append(int(l))
                p_seq.append(int(p) if int(p) != -100 else 0)  # map pad to O
            all_pred_ids.append(p_seq)
            all_gold_ids.append(t_seq)

    pred_labels = [[id2label[i] for i in seq] for seq in all_pred_ids]
    gold_labels = [[id2label[i] for i in seq] for seq in all_gold_ids]
    return pred_labels, gold_labels, raw_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to trained model dir")
    ap.add_argument("--dataset", required=True, choices=["conll2003", "wnut17", "ontonotes"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_seq_length", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    model, decoder_type = load_model(args.model)
    with open(os.path.join(args.model, "config_used.json")) as f:
        cfg = json.load(f)
    backbone = cfg["model"]["backbone"]
    encoding = cfg["data"].get("encoding", "bio")

    ds, tokenizer, id2label = load_dataset_for_eval(
        args.dataset, args.model, backbone, encoding, args.max_seq_length, args.split,
    )
    if ds is None:
        print(f"[evaluate] dataset {args.dataset} unavailable; skipping")
        return

    pred_labels, gold_labels, raw_tokens = run_inference(
        model, ds, tokenizer, decoder_type, id2label, args.batch_size,
    )

    metrics = {
        "f1": f1_score(gold_labels, pred_labels),
        "precision": precision_score(gold_labels, pred_labels),
        "recall": recall_score(gold_labels, pred_labels),
    }
    report = classification_report(gold_labels, pred_labels, output_dict=True, zero_division=0)
    for ent in ["PER", "LOC", "ORG", "MISC"]:
        if ent in report:
            metrics[f"f1_{ent}"] = report[ent]["f1-score"]
    print(json.dumps(metrics, indent=2))

    out_path = args.output or os.path.join(
        args.model, f"predictions_{args.dataset}_{args.split}.json"
    )
    entries = []
    for i, (preds, gold) in enumerate(zip(pred_labels, gold_labels)):
        entry = {"sentence_id": i, "gold_labels": gold, "pred_labels": preds}
        if raw_tokens is not None and i < len(raw_tokens):
            entry["tokens"] = raw_tokens[i]
        entries.append(entry)

    with open(out_path, "w") as f:
        json.dump({"metrics": metrics, "predictions": entries}, f, indent=2)
    print(f"[evaluate] wrote {out_path}")


if __name__ == "__main__":
    main()
