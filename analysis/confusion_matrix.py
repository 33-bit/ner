"""Entity-type confusion matrix from predictions JSON."""
import argparse
import json
import os
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from analysis.error_analysis import extract_entities, categorize_errors


def build_confusion(predictions, entity_types):
    # Rows = gold type, cols = predicted type. Include "NONE" for missed/hallucinated.
    labels = list(entity_types) + ["NONE"]
    idx = {l: i for i, l in enumerate(labels)}
    mat = np.zeros((len(labels), len(labels)), dtype=int)

    missed_by_type = Counter()
    halluc_by_type = Counter()

    for item in predictions:
        gold_ents = extract_entities(item["gold_labels"])
        pred_ents = extract_entities(item["pred_labels"])
        # Match exact
        used_gold = set()
        used_pred = set()
        for gi, ge in enumerate(gold_ents):
            for pj, pe in enumerate(pred_ents):
                if pj in used_pred:
                    continue
                if ge.start == pe.start and ge.end == pe.end:
                    mat[idx[ge.type], idx[pe.type]] += 1
                    used_gold.add(gi)
                    used_pred.add(pj)
                    break
        # Missed
        for gi, ge in enumerate(gold_ents):
            if gi not in used_gold:
                mat[idx[ge.type], idx["NONE"]] += 1
                missed_by_type[ge.type] += 1
        # Hallucinated
        for pj, pe in enumerate(pred_ents):
            if pj not in used_pred:
                mat[idx["NONE"], idx[pe.type]] += 1
                halluc_by_type[pe.type] += 1

    return mat, labels, missed_by_type, halluc_by_type


def plot_heatmap(mat, labels, title, out_path):
    plt.figure(figsize=(7, 6))
    sns.heatmap(mat, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, cbar=False)
    plt.xlabel("Predicted")
    plt.ylabel("Gold")
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out_dir", default="results/figures")
    ap.add_argument("--entity_types", nargs="+", default=["PER", "LOC", "ORG", "MISC"])
    args = ap.parse_args()

    with open(args.predictions) as f:
        data = json.load(f)
    mat, labels, missed, halluc = build_confusion(data["predictions"], args.entity_types)

    base = os.path.splitext(os.path.basename(args.predictions))[0]
    out_path = os.path.join(args.out_dir, f"{base}_confusion.png")
    plot_heatmap(mat, labels, f"Entity Type Confusion — {base}", out_path)

    summary = {
        "confusion_matrix": mat.tolist(),
        "labels": labels,
        "missed_by_type": dict(missed),
        "hallucinated_by_type": dict(halluc),
    }
    summary_path = os.path.join(args.out_dir, f"{base}_confusion.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[confusion_matrix] heatmap -> {out_path}")
    print(f"[confusion_matrix] summary -> {summary_path}")


if __name__ == "__main__":
    main()
