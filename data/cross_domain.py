"""Zero-shot cross-domain dataset loading: WNUT-17 and OntoNotes 5.0.

Maps source labels to CoNLL-2003 BIO label set (PER / LOC / ORG / MISC).
"""
from typing import List, Optional, Tuple
from datasets import load_dataset

from data.dataset import _align_labels, load_tokenizer
from data.encoding import BIO_LABELS, BIO_L2I, BIOES_LABELS, BIOES_L2I, bio_to_bioes


# WNUT-17 labels -> CoNLL-2003 types
WNUT_DATASET = "manu/wnut_17"
WNUT_MAP = {
    "person": "PER", "location": "LOC",
    "corporation": "ORG", "group": "ORG",
    "creative-work": "MISC", "product": "MISC",
}

# OntoNotes labels -> CoNLL-2003 types (unmapped become O)
ONTO_MAP = {
    "PERSON": "PER", "GPE": "LOC", "LOC": "LOC",
    "ORG": "ORG", "NORP": "MISC", "EVENT": "MISC",
}

ONTONOTES_DATA_FILES = {
    split: (
        "hf://datasets/tner/ontonotes5@refs%2Fconvert%2Fparquet/"
        f"ontonotes5/{split}/0000.parquet"
    )
    for split in ("train", "validation", "test")
}
ONTONOTES_ID2TAG = (
    "O", "B-CARDINAL", "B-DATE", "I-DATE", "B-PERSON", "I-PERSON", "B-NORP",
    "B-GPE", "I-GPE", "B-LAW", "I-LAW", "B-ORG", "I-ORG", "B-PERCENT",
    "I-PERCENT", "B-ORDINAL", "B-MONEY", "I-MONEY", "B-WORK_OF_ART",
    "I-WORK_OF_ART", "B-FAC", "B-TIME", "I-CARDINAL", "B-LOC", "B-QUANTITY",
    "I-QUANTITY", "I-NORP", "I-LOC", "B-PRODUCT", "I-TIME", "B-EVENT",
    "I-EVENT", "I-FAC", "B-LANGUAGE", "I-PRODUCT", "I-ORDINAL", "I-LANGUAGE",
)


def _wnut_id2tag_from_features(feat):
    """HF wnut_17 feature names look like 'B-corporation' etc."""
    return feat.feature.names


def _ontonotes_id2tag_from_features(feat):
    try:
        return feat.feature.names
    except AttributeError:
        return ONTONOTES_ID2TAG


def _remap_bio_tag(tag: str, mapping: dict) -> str:
    if tag == "O":
        return "O"
    parts = tag.split("-", 1)
    if len(parts) != 2:
        return "O"
    prefix, ent = parts
    new = mapping.get(ent)
    if new is None:
        return "O"
    return f"{prefix}-{new}"


def _tokenize_and_align(tokens_list, word_labels_ids, tokenizer, max_seq_length):
    tokenized = tokenizer(
        tokens_list,
        is_split_into_words=True,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
    )
    tokenized["labels"] = _align_labels(tokenized, word_labels_ids, None)
    return tokenized


def _labels_to_ids(bio_tags_seq: List[str], encoding: str) -> List[int]:
    if encoding == "bio":
        return [BIO_L2I[t] for t in bio_tags_seq]
    tags = bio_to_bioes(bio_tags_seq)
    return [BIOES_L2I[t] for t in tags]


def load_wnut17(backbone: str, max_seq_length: int = 128, encoding: str = "bio",
                split: str = "test"):
    ds = load_dataset(WNUT_DATASET, split=split)
    id2tag = _wnut_id2tag_from_features(ds.features["ner_tags"])
    tokenizer = load_tokenizer(backbone)

    def remap(batch):
        tokens_list = batch["tokens"]
        word_label_ids = []
        for tag_ids in batch["ner_tags"]:
            src = [id2tag[i] for i in tag_ids]
            bio = [_remap_bio_tag(t, WNUT_MAP) for t in src]
            word_label_ids.append(_labels_to_ids(bio, encoding))
        out = _tokenize_and_align(tokens_list, word_label_ids, tokenizer, max_seq_length)
        out["tokens"] = tokens_list
        return out

    processed = ds.map(remap, batched=True, remove_columns=ds.column_names)
    return processed, tokenizer


def load_ontonotes(backbone: str, max_seq_length: int = 128, encoding: str = "bio",
                split: str = "test") -> Optional[Tuple]:
    """Load the official tner/ontonotes5 converted Parquet data."""
    tokenizer = load_tokenizer(backbone)
    ds = load_dataset("parquet", data_files=ONTONOTES_DATA_FILES, split=split)
    id2tag = _ontonotes_id2tag_from_features(ds.features["tags"])

    def remap(batch):
        tokens_list = batch["tokens"]
        word_label_ids = []
        for tag_ids in batch["tags"]:
            src = [id2tag[i] if i < len(id2tag) else "O" for i in tag_ids]
            bio = [_remap_bio_tag(t, ONTO_MAP) for t in src]
            word_label_ids.append(_labels_to_ids(bio, encoding))
        out = _tokenize_and_align(tokens_list, word_label_ids, tokenizer, max_seq_length)
        out["tokens"] = tokens_list
        return out

    processed = ds.map(remap, batched=True, remove_columns=ds.column_names)
    return processed, tokenizer
