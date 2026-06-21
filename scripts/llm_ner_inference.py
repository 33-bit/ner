"""Run LLM NER inference and write prediction JSON files."""
import argparse
import json
import os
import sys
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from datasets import load_dataset
from openai import OpenAI
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data.cross_domain import (  # noqa: E402
    ONTO_MAP,
    ONTONOTES_DATA_FILES,
    WNUT_DATASET,
    WNUT_MAP,
    _ontonotes_id2tag_from_features,
    _remap_bio_tag,
    _wnut_id2tag_from_features,
)
from data.dataset import _CONLL_ID2TAG, load_conll_raw  # noqa: E402


ENTITY_TYPES = ("PER", "LOC", "ORG", "MISC")
METHODS = ("zero_shot", "few_shot")
DEFAULT_OUTPUT_DIR = "results/llm"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"
ENV_PATH = REPO_ROOT / ".env"
PROMPT_VERSION = "universal_v1"

LABEL_GUIDANCE = """Entity labels:
- PER: a specifically named person. Include a username or handle only when it clearly identifies a person.
- LOC: a named geographic or geopolitical place, such as a country, city, region, landmark, or natural location.
- ORG: a named organization, corporation, institution, agency, team, or organized group.
- MISC: a specifically named entity that is not PER, LOC, or ORG, such as a nationality, event, product, creative work, or other proper name."""

RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ner_entities",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                            "type": {"type": "string", "enum": list(ENTITY_TYPES)},
                        },
                        "required": ["start", "end", "type"],
                    },
                }
            },
            "required": ["entities"],
        },
    },
}


@dataclass(frozen=True)
class NerExample:
    sentence_id: int
    tokens: List[str]
    labels: List[str]


def load_env(path: Path = ENV_PATH) -> None:
    if not path.exists():
        return

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def load_examples(dataset_name: str, split: str, limit: Optional[int]) -> List[NerExample]:
    loaders = {
        "conll2003": load_conll_examples,
        "wnut17": load_wnut_examples,
        "ontonotes": load_ontonotes_examples,
    }
    examples = loaders[dataset_name](split)
    return list(islice(examples, limit)) if limit is not None else list(examples)


def load_conll_examples(split: str) -> Iterable[NerExample]:
    for idx, row in enumerate(load_conll_raw()[split]):
        yield NerExample(
            idx,
            [str(token) for token in row["tokens"]],
            [_CONLL_ID2TAG[int(tag_id)] for tag_id in row["ner_tags"]],
        )


def load_wnut_examples(split: str) -> Iterable[NerExample]:
    dataset = load_dataset(WNUT_DATASET, split=split)
    id2tag = _wnut_id2tag_from_features(dataset.features["ner_tags"])
    for idx, row in enumerate(dataset):
        source_tags = [id2tag[int(tag_id)] for tag_id in row["ner_tags"]]
        yield NerExample(
            idx,
            [str(token) for token in row["tokens"]],
            [_remap_bio_tag(tag, WNUT_MAP) for tag in source_tags],
        )


def load_ontonotes_examples(split: str) -> Iterable[NerExample]:
    dataset = _load_ontonotes_dataset(split)
    id2tag = _ontonotes_id2tag_from_features(dataset.features["tags"])
    for idx, row in enumerate(dataset):
        source_tags = [id2tag[int(tag_id)] if int(tag_id) < len(id2tag) else "O" for tag_id in row["tags"]]
        yield NerExample(
            idx,
            [str(token) for token in row["tokens"]],
            [_remap_bio_tag(tag, ONTO_MAP) for tag in source_tags],
        )


def _load_ontonotes_dataset(split: str):
    return load_dataset("parquet", data_files=ONTONOTES_DATA_FILES, split=split)


def select_few_shot_examples(k: int) -> List[NerExample]:
    return list(islice((example for example in load_conll_examples("train") if bio_to_entities(example.labels)), k))


def bio_to_entities(labels: Sequence[str]) -> List[Dict]:
    entities = []
    i = 0
    while i < len(labels):
        label = labels[i]
        if label == "O" or "-" not in label:
            i += 1
            continue

        _, entity_type = label.split("-", 1)
        start = i
        i += 1
        while i < len(labels) and labels[i] == f"I-{entity_type}":
            i += 1
        if entity_type in ENTITY_TYPES:
            entities.append({"start": start, "end": i, "type": entity_type})
    return entities


def entities_to_bio(entities: Sequence[Dict], n_tokens: int) -> List[str]:
    labels = ["O"] * n_tokens
    used = set()
    for entity in entities:
        if isinstance(entity, dict):
            start, end, entity_type = entity.get("start"), entity.get("end"), entity.get("type")
        elif isinstance(entity, (list, tuple)) and len(entity) == 3:
            start, end, entity_type = entity
        else:
            continue
        if entity_type not in ENTITY_TYPES or not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end <= start or end > n_tokens or any(i in used for i in range(start, end)):
            continue

        labels[start] = f"B-{entity_type}"
        for idx in range(start + 1, end):
            labels[idx] = f"I-{entity_type}"
        used.update(range(start, end))
    return labels


def build_messages(
    example: NerExample,
    few_shot_examples: Sequence[NerExample],
) -> List[Dict[str, str]]:
    parts = [
        LABEL_GUIDANCE,
        """Annotation rules:
- Label only specifically named entities, not common nouns or generic descriptions.
- Select the smallest complete span that contains the full entity name.
- Include all tokens in a multi-token name, but exclude surrounding punctuation and titles unless they are part of the official name.
- Do not create overlapping entities.
- Use the sentence context to resolve ambiguity. When uncertain, prefer no entity instead of guessing.
- For ORG versus MISC, use ORG for an organized body and MISC only for a supported non-organization category.""",
        "Output JSON with an `entities` array. Each entity must contain integer `start`, integer `end`, and `type`.",
        "Use the displayed token indices. `start` is inclusive and `end` is exclusive.",
        "Return {\"entities\": []} if there are no entities.",
    ]
    if few_shot_examples:
        parts.append("\nExamples:")
        parts.extend(format_prompt_example(example, include_gold=True) for example in few_shot_examples)

    parts.append("\nTarget:")
    parts.append(format_prompt_example(example, include_gold=False))
    return [
        {"role": "system", "content": "You are a named entity recognition annotator. Return JSON only."},
        {"role": "user", "content": "\n".join(parts)},
    ]


def format_prompt_example(example: NerExample, include_gold: bool) -> str:
    tokens = "\n".join(f"{idx}: {json.dumps(token, ensure_ascii=False)}" for idx, token in enumerate(example.tokens))
    text = f"Tokens:\n{tokens}"
    if include_gold:
        text += "\nOutput:\n" + json.dumps({"entities": bio_to_entities(example.labels)}, ensure_ascii=False)
    return text


def predict_labels(
    client: OpenAI,
    model: str,
    temperature: float,
    example: NerExample,
    few_shot_examples: Sequence[NerExample],
) -> List[str]:
    response = client.chat.completions.create(
        model=model,
        messages=build_messages(example, few_shot_examples),
        temperature=temperature,
        response_format=RESPONSE_FORMAT,
    )
    payload = json.loads(response.choices[0].message.content or "{}")
    if isinstance(payload, list):
        entities = payload
    elif isinstance(payload, dict):
        entities = payload.get("entities", [])
    else:
        entities = []
    return entities_to_bio(entities, len(example.tokens))


def run_inference(
    client: OpenAI,
    args: argparse.Namespace,
    dataset_name: str,
    method: str,
    examples: Sequence[NerExample],
    few_shot_examples: Sequence[NerExample],
) -> Path:
    output_dir = Path(args.output_dir)
    name = f"predictions_{dataset_name}_{method}_{slug(args.llm_model)}_{PROMPT_VERSION}"
    jsonl_path = output_dir / f"{name}.jsonl"
    output_path = output_dir / f"{name}.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = load_jsonl(jsonl_path)
    pending = [
        example
        for example in examples
        if example.sentence_id >= args.start_id and example.sentence_id not in saved
    ]
    shots = few_shot_examples if method == "few_shot" else []
    with jsonl_path.open("a") as stream:
        for example in tqdm(pending, desc=f"{dataset_name}/{method}"):
            pred_labels = predict_labels(
                client,
                args.llm_model,
                args.temperature,
                example,
                shots,
            )
            entry = {
                "sentence_id": example.sentence_id,
                "tokens": example.tokens,
                "gold_labels": example.labels,
                "pred_labels": pred_labels,
            }
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            saved[example.sentence_id] = entry

    predictions = [saved[sentence_id] for sentence_id in sorted(saved)]
    metrics = (
        compute_metrics(
            [entry["gold_labels"] for entry in predictions],
            [entry["pred_labels"] for entry in predictions],
        )
        if predictions
        else {}
    )
    with output_path.open("w") as f:
        json.dump({
            "dataset": dataset_name,
            "method": method,
            "llm_model": args.llm_model,
            "prompt_version": PROMPT_VERSION,
            "metrics": metrics,
            "predictions": predictions,
        }, f, indent=2, ensure_ascii=False)

    print(f"[llm_ner] {dataset_name}/{method} metrics: {json.dumps(metrics)}")
    print(f"[llm_ner] wrote {output_path}")
    return output_path


def load_jsonl(path: Path) -> Dict[int, Dict]:
    if not path.exists():
        return {}
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {int(entry["sentence_id"]): entry for entry in entries}


def compute_metrics(gold_labels: Sequence[Sequence[str]], pred_labels: Sequence[Sequence[str]]) -> Dict[str, float]:
    metrics = {
        "f1": f1_score(gold_labels, pred_labels),
        "precision": precision_score(gold_labels, pred_labels),
        "recall": recall_score(gold_labels, pred_labels),
    }
    report = classification_report(gold_labels, pred_labels, output_dict=True, zero_division=0)
    for entity_type in ENTITY_TYPES:
        if entity_type in report:
            metrics[f"f1_{entity_type}"] = report[entity_type]["f1-score"]
    return metrics


def slug(value: str) -> str:
    return "".join(char if char.isalnum() else "_" for char in value).strip("_").lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["conll2003", "wnut17", "ontonotes"],
                        choices=["conll2003", "wnut17", "ontonotes"])
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start_id", type=int, default=0)
    parser.add_argument("--llm_model", default=os.getenv("MODEL", DEFAULT_MODEL))
    parser.add_argument("--api_base", default=os.getenv("BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--few_shot_k", type=int, default=3)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    api_key = os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError("Set API_KEY in .env before running LLM inference")

    client = OpenAI(api_key=api_key, base_url=args.api_base, timeout=args.timeout)
    few_shot_examples = select_few_shot_examples(args.few_shot_k) if "few_shot" in args.methods else []
    for dataset_name in args.datasets:
        examples = load_examples(dataset_name, args.split, args.limit)
        for method in args.methods:
            run_inference(client, args, dataset_name, method, examples, few_shot_examples)


if __name__ == "__main__":
    main()
