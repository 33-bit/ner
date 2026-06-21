"""Unified CoNLL-2003 loading + tokenization with subword alignment."""
from typing import Dict, Tuple
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer

from data.encoding import (
    BIO_LABELS, BIOES_LABELS, BIO_L2I, BIOES_L2I, bio_to_bioes,
)

# CoNLL-2003 HF label indices (default order from datasets):
# 0:O 1:B-PER 2:I-PER 3:B-ORG 4:I-ORG 5:B-LOC 6:I-LOC 7:B-MISC 8:I-MISC
_CONLL_ID2TAG = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
_CONLL_DATASET_NAME = "BramVanroy/conll2003"


def _needs_prefix_space(backbone: str) -> bool:
    # RoBERTa-family BPE requires add_prefix_space when using pre-tokenized input
    return "roberta" in backbone.lower()


def load_tokenizer(backbone: str):
    kwargs = {"use_fast": True}
    if _needs_prefix_space(backbone):
        kwargs["add_prefix_space"] = True
    return AutoTokenizer.from_pretrained(backbone, **kwargs)


def load_conll_raw():
    """Load the Parquet-backed CoNLL-2003 mirror.

    The canonical `conll2003` HF repo still uses a dataset script, which modern
    `datasets` versions no longer support. This mirror preserves the same schema.
    """
    return load_dataset(_CONLL_DATASET_NAME)


def _align_labels(tokenized, word_label_ids_batch, label2id_size):
    """First subword gets word's label; continuation -> -100. Special tokens -> -100."""
    out = []
    for i, word_labels in enumerate(word_label_ids_batch):
        word_ids = tokenized.word_ids(batch_index=i)
        prev = None
        aligned = []
        for wid in word_ids:
            if wid is None:
                aligned.append(-100)
            elif wid != prev:
                aligned.append(int(word_labels[wid]))
            else:
                aligned.append(-100)
            prev = wid
        out.append(aligned)
    return out


def _map_tokens_to_labels(example_tags_bio, encoding: str):
    """Convert a list of BIO tag strings to integer ids under chosen encoding."""
    if encoding == "bio":
        return [BIO_L2I[t] for t in example_tags_bio]
    if encoding == "bioes":
        tags = bio_to_bioes(example_tags_bio)
        return [BIOES_L2I[t] for t in tags]
    raise ValueError(f"Unknown encoding: {encoding}")


def load_conll_dataset(
    backbone: str,
    max_seq_length: int = 128,
    encoding: str = "bio",
) -> Tuple[DatasetDict, object, Dict]:
    raw = load_conll_raw()
    tokenizer = load_tokenizer(backbone)
    labels = BIO_LABELS if encoding == "bio" else BIOES_LABELS
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    def tokenize_and_align(batch):
        tokens = batch["tokens"]
        # Convert per-example ner_tags (ints) to BIO strings, then to target encoding ids
        word_label_ids = []
        for tag_ids in batch["ner_tags"]:
            bio_strs = [_CONLL_ID2TAG[i] for i in tag_ids]
            word_label_ids.append(_map_tokens_to_labels(bio_strs, encoding))

        tokenized = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=max_seq_length,
            padding=False,
        )
        tokenized["labels"] = _align_labels(tokenized, word_label_ids, len(labels))
        return tokenized

    cols = raw["train"].column_names
    processed = raw.map(tokenize_and_align, batched=True, remove_columns=cols)

    # Sanity check: print one aligned example
    ex = processed["train"][0]
    toks = tokenizer.convert_ids_to_tokens(ex["input_ids"])
    aligned = [(t, id2label.get(l, "IGN") if l != -100 else "IGN") for t, l in zip(toks, ex["labels"])]
    print(f"[dataset] backbone={backbone} encoding={encoding} n_labels={len(labels)}")
    print(f"[dataset] sample aligned (first 20): {aligned[:20]}")

    meta = {"labels": labels, "label2id": label2id, "id2label": id2label}
    return processed, tokenizer, meta


if __name__ == "__main__":
    import sys
    backbone = sys.argv[1] if len(sys.argv) > 1 else "bert-base-cased"
    load_conll_dataset(backbone)
