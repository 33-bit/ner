"""Run cross-domain evaluation across all trained models, emit CSV."""
import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


def is_model_dir(p: Path) -> bool:
    return (p / "head_config.json").exists() and (p / "config_used.json").exists()


def load_conll_f1(model_dir: Path):
    test_results = model_dir / "test_results.json"
    if not test_results.exists():
        return None
    with open(test_results) as f:
        r = json.load(f)
    # Keys prefixed test_
    out = {}
    for k in ["test_f1", "test_precision", "test_recall",
              "test_f1_PER", "test_f1_LOC", "test_f1_ORG", "test_f1_MISC"]:
        if k in r:
            out[k.replace("test_", "conll_")] = r[k]
    return out


def run_eval(model_dir: Path, dataset: str):
    script = Path(__file__).resolve().parent.parent / "scripts" / "evaluate.py"
    out_json = model_dir / f"predictions_{dataset}_test.json"
    cmd = [sys.executable, str(script), "--model", str(model_dir), "--dataset", dataset]
    print(f"  -> {dataset}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"  !! eval failed for {model_dir.name}/{dataset}: {e}")
        return None
    if not out_json.exists():
        return None
    with open(out_json) as f:
        return json.load(f)["metrics"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", required=True)
    ap.add_argument("--output", default="results/tables/cross_domain.csv")
    ap.add_argument("--skip_if_exists", action="store_true")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    rows = []
    for sub in sorted(models_dir.iterdir()):
        if not sub.is_dir() or not is_model_dir(sub):
            continue
        print(f"[cross_domain] model: {sub.name}")
        conll = load_conll_f1(sub) or {}

        wnut_preds = sub / "predictions_wnut17_test.json"
        onto_preds = sub / "predictions_ontonotes_test.json"

        wnut = None
        if args.skip_if_exists and wnut_preds.exists():
            with open(wnut_preds) as f:
                wnut = json.load(f)["metrics"]
        else:
            wnut = run_eval(sub, "wnut17")

        onto = None
        if args.skip_if_exists and onto_preds.exists():
            with open(onto_preds) as f:
                onto = json.load(f)["metrics"]
        else:
            onto = run_eval(sub, "ontonotes")

        row = {"model": sub.name}
        row.update(conll)
        if wnut:
            row["wnut_f1"] = wnut.get("f1")
            for ent in ["PER", "LOC", "ORG", "MISC"]:
                row[f"wnut_f1_{ent}"] = wnut.get(f"f1_{ent}")
        if onto:
            row["onto_f1"] = onto.get("f1")
            for ent in ["PER", "LOC", "ORG", "MISC"]:
                row[f"onto_f1_{ent}"] = onto.get(f"f1_{ent}")

        if row.get("conll_f1") is not None:
            if row.get("wnut_f1") is not None:
                row["delta_wnut"] = row["wnut_f1"] - row["conll_f1"]
            if row.get("onto_f1") is not None:
                row["delta_onto"] = row["onto_f1"] - row["conll_f1"]

        rows.append(row)

    if not rows:
        print("[cross_domain] no trained models found.")
        return

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    # model column first
    keys = ["model"] + [k for k in keys if k != "model"]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[cross_domain] wrote {args.output}")


if __name__ == "__main__":
    main()
