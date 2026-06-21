"""Gradio demo for a trained NER model."""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import gradio as gr
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.token_classifier import TokenClassifier
from models.crf_classifier import CRFTokenClassifier
from analysis.error_analysis import extract_entities


EXAMPLES = [
    "Barack Obama was born in Hawaii and later served as president of the United States.",
    "Apple unveiled the new iPhone at its Cupertino headquarters on Tuesday.",
    "omg just saw @taylorswift13 at MSG last nite it was lit lol",
    "gonna grab a Big Mac from McDonalds in NYC brb",
    "The European Union imposed new sanctions on Russia following the G20 summit in Rome.",
]


def load_model(model_dir):
    with open(os.path.join(model_dir, "head_config.json")) as f:
        hc = json.load(f)
    if hc["decoder"] == "crf":
        model = CRFTokenClassifier.from_pretrained(model_dir)
    else:
        model = TokenClassifier.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    with open(os.path.join(model_dir, "label_map.json")) as f:
        lm = json.load(f)
    id2label = {int(k): v for k, v in lm["id2label"].items()}
    return model, tokenizer, id2label, hc["decoder"]


@torch.no_grad()
def predict(model, tokenizer, id2label, decoder_type, text):
    words = text.split()
    if not words:
        return [], {}
    enc = tokenizer([words], is_split_into_words=True, return_tensors="pt", truncation=True, max_length=256)
    word_ids = enc.word_ids(batch_index=0)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    out = model(**enc)
    logits = out["logits"]

    confidences = None
    if decoder_type == "softmax":
        probs = torch.softmax(logits, dim=-1)[0]
        preds = probs.argmax(dim=-1).cpu().tolist()
        confs = probs.max(dim=-1).values.cpu().tolist()
        confidences = confs
    else:
        preds = logits[0].cpu().tolist()

    # Pick first-subword per word
    word_labels, word_confs = [], []
    prev = None
    for i, wid in enumerate(word_ids):
        if wid is None or wid == prev:
            continue
        prev = wid
        pid = preds[i]
        word_labels.append(id2label.get(int(pid), "O") if int(pid) != -100 else "O")
        if confidences is not None:
            word_confs.append(float(confidences[i]))

    # Pad to len(words)
    while len(word_labels) < len(words):
        word_labels.append("O")
        if confidences is not None:
            word_confs.append(0.0)

    entities = extract_entities(word_labels)
    spans = []
    for e in entities:
        span_text = " ".join(words[e.start:e.end])
        conf = None
        if confidences is not None:
            conf = sum(word_confs[e.start:e.end]) / max(1, (e.end - e.start))
        spans.append({"entity": e.type, "text": span_text,
                    "start_word": e.start, "end_word": e.end,
                    "confidence": conf})

    # Build HighlightedText output
    highlights = []
    i = 0
    ent_map = {(e.start, e.end): e.type for e in entities}
    while i < len(words):
        matched = False
        for (s, ee), t in ent_map.items():
            if s == i:
                highlights.append((" ".join(words[s:ee]) + " ", t))
                i = ee
                matched = True
                break
        if not matched:
            highlights.append((words[i] + " ", None))
            i += 1

    return highlights, {"entities": spans}


def build_ui(model_dir):
    model, tokenizer, id2label, decoder_type = load_model(model_dir)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def infer(text):
        return predict(model, tokenizer, id2label, decoder_type, text)

    with gr.Blocks(title="NER Demo") as demo:
        gr.Markdown(f"# NER Demo\nModel: `{model_dir}` · decoder: `{decoder_type}`")
        inp = gr.Textbox(label="Input text", lines=3, value=EXAMPLES[0])
        btn = gr.Button("Predict", variant="primary")
        hi = gr.HighlightedText(label="Entities", combine_adjacent=False)
        js = gr.JSON(label="Raw predictions")
        btn.click(infer, inputs=inp, outputs=[hi, js])
        gr.Examples(examples=[[e] for e in EXAMPLES], inputs=inp)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    demo = build_ui(args.model)
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
