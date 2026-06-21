"""Error taxonomy for NER predictions.

Categorizes each error as Boundary / Type / Missed / Hallucinated.
Aggregates by error type, entity type, and entity length.
"""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Entity:
    type: str
    start: int  # inclusive
    end: int    # exclusive


def extract_entities(labels: List[str]) -> List[Entity]:
    """Extract entities from a BIO/BIOES label sequence."""
    ents = []
    i = 0
    n = len(labels)
    while i < n:
        tag = labels[i]
        if tag == "O":
            i += 1
            continue
        if "-" not in tag:
            i += 1
            continue
        prefix, ent = tag.split("-", 1)
        if prefix == "S":
            ents.append(Entity(ent, i, i + 1))
            i += 1
            continue
        if prefix in ("B", "I"):  # tolerate stray I- starts
            j = i + 1
            while j < n:
                ntag = labels[j]
                if ntag == "O" or "-" not in ntag:
                    break
                np_, ne_ = ntag.split("-", 1)
                if ne_ != ent:
                    break
                if np_ in ("B", "S"):  # new entity start
                    break
                if np_ == "E":
                    j += 1
                    break
                # I-continues
                j += 1
            ents.append(Entity(ent, i, j))
            i = j
            continue
        if prefix == "E":
            # orphan E: treat as single-token
            ents.append(Entity(ent, i, i + 1))
            i += 1
            continue
        i += 1
    return ents


def _overlap(a: Entity, b: Entity) -> bool:
    return not (a.end <= b.start or b.end <= a.start)


def categorize_errors(gold: List[Entity], pred: List[Entity]):
    """Return list of (category, gold_or_None, pred_or_None)."""
    errors = []
    matched_pred = set()
    matched_gold = set()

    # Exact matches first
    gold_key = {(e.type, e.start, e.end): i for i, e in enumerate(gold)}
    for j, pe in enumerate(pred):
        if (pe.type, pe.start, pe.end) in gold_key:
            gi = gold_key[(pe.type, pe.start, pe.end)]
            matched_gold.add(gi)
            matched_pred.add(j)

    # Inspect remaining
    for gi, ge in enumerate(gold):
        if gi in matched_gold:
            continue
        overlapping = [j for j, pe in enumerate(pred)
                       if j not in matched_pred and _overlap(ge, pe)]
        if not overlapping:
            errors.append(("missed", ge, None))
            continue
        # Pick first overlapping pred
        j = overlapping[0]
        pe = pred[j]
        matched_pred.add(j)
        if pe.type == ge.type and (pe.start != ge.start or pe.end != ge.end):
            errors.append(("boundary", ge, pe))
        elif pe.type != ge.type and pe.start == ge.start and pe.end == ge.end:
            errors.append(("type", ge, pe))
        else:
            # Both type and span differ — treat as boundary+type; label as boundary
            errors.append(("boundary_type", ge, pe))

    for j, pe in enumerate(pred):
        if j in matched_pred:
            continue
        errors.append(("hallucinated", None, pe))

    return errors


def analyze_file(path: str):
    with open(path) as f:
        data = json.load(f)
    preds = data["predictions"]

    by_category = Counter()
    by_entity_type = defaultdict(Counter)
    by_length = defaultdict(Counter)
    examples = defaultdict(list)

    total_gold = 0
    total_pred = 0

    for item in preds:
        gold_ents = extract_entities(item["gold_labels"])
        pred_ents = extract_entities(item["pred_labels"])
        total_gold += len(gold_ents)
        total_pred += len(pred_ents)
        errs = categorize_errors(gold_ents, pred_ents)
        for cat, g, p in errs:
            by_category[cat] += 1
            ent_type = (g.type if g else p.type)
            by_entity_type[ent_type][cat] += 1
            length = (g.end - g.start) if g else (p.end - p.start)
            by_length[length][cat] += 1
            if len(examples[cat]) < 10:
                examples[cat].append({
                    "sentence_id": item.get("sentence_id"),
                    "tokens": item.get("tokens"),
                    "gold": g.__dict__ if g else None,
                    "pred": p.__dict__ if p else None,
                })

    return {
        "file": path,
        "total_gold": total_gold,
        "total_pred": total_pred,
        "by_category": dict(by_category),
        "by_entity_type": {k: dict(v) for k, v in by_entity_type.items()},
        "by_length": {k: dict(v) for k, v in sorted(by_length.items())},
        "examples": {k: v for k, v in examples.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", nargs="+", required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    results = [analyze_file(p) for p in args.predictions]
    out = {"analyses": results}
    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[error_analysis] wrote {args.output}")
    else:
        print(json.dumps({"by_category": [r["by_category"] for r in results],
                          "files": [r["file"] for r in results]}, indent=2))


if __name__ == "__main__":
    main()
