"""BIO <-> BIOES conversion utilities."""
from typing import List

BIO_LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG", "B-MISC", "I-MISC"]
BIOES_LABELS = ["O",
                "B-PER", "I-PER", "E-PER", "S-PER",
                "B-LOC", "I-LOC", "E-LOC", "S-LOC",
                "B-ORG", "I-ORG", "E-ORG", "S-ORG",
                "B-MISC", "I-MISC", "E-MISC", "S-MISC"]

BIO_L2I = {l: i for i, l in enumerate(BIO_LABELS)}
BIO_I2L = {i: l for i, l in enumerate(BIO_LABELS)}
BIOES_L2I = {l: i for i, l in enumerate(BIOES_LABELS)}
BIOES_I2L = {i: l for i, l in enumerate(BIOES_LABELS)}


def _split(tag: str):
    if tag == "O":
        return "O", None
    return tag.split("-", 1)[0], tag.split("-", 1)[1]


def bio_to_bioes(tags: List[str]) -> List[str]:
    out = []
    n = len(tags)
    for i, t in enumerate(tags):
        p, ent = _split(t)
        if p == "O":
            out.append("O")
            continue
        nxt_p, nxt_ent = _split(tags[i + 1]) if i + 1 < n else ("O", None)
        cont = nxt_p == "I" and nxt_ent == ent
        if p == "B":
            out.append(f"S-{ent}" if not cont else f"B-{ent}")
        elif p == "I":
            out.append(f"I-{ent}" if cont else f"E-{ent}")
        else:
            out.append(t)
    return out


def bioes_to_bio(tags: List[str]) -> List[str]:
    out = []
    for t in tags:
        p, ent = _split(t)
        if p == "O":
            out.append("O")
        elif p in ("B", "S"):
            out.append(f"B-{ent}")
        else:  # I, E
            out.append(f"I-{ent}")
    return out


def _tests():
    assert bio_to_bioes(["B-PER", "O"]) == ["S-PER", "O"], "single-token entity"
    assert bio_to_bioes(["B-PER", "I-PER"]) == ["B-PER", "E-PER"], "two-token entity"
    assert bio_to_bioes(["B-PER", "I-PER", "I-PER"]) == ["B-PER", "I-PER", "E-PER"], "three-token"
    assert bio_to_bioes(["B-PER", "B-LOC"]) == ["S-PER", "S-LOC"], "adjacent different types"
    assert bio_to_bioes(["O", "B-ORG", "I-ORG", "O", "B-MISC"]) == ["O", "B-ORG", "E-ORG", "O", "S-MISC"]
    assert bioes_to_bio(["S-PER", "O", "B-LOC", "E-LOC"]) == ["B-PER", "O", "B-LOC", "I-LOC"]
    print("encoding tests pass")


if __name__ == "__main__":
    _tests()
