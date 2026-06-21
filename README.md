# NER: Cross-Architecture and Cross-Domain Study

Fine-tune BERT, RoBERTa, DeBERTa, and ELECTRA on CoNLL-2003 with Cross-Entropy / Focal Loss / CRF decoding. Evaluate cross-domain on WNUT-17 and OntoNotes.

## Setup

```bash
pip install -r requirements.txt
```

## Training

```bash
python scripts/train.py --config configs/bert_ce.yaml
```

Train all 12 models:

```bash
bash scripts/run_all.sh
```

## Evaluation

```bash
python scripts/evaluate.py --model results/bert_ce --dataset conll2003 --split test
python scripts/evaluate.py --model results/bert_ce --dataset wnut17
python scripts/evaluate.py --model results/bert_ce --dataset ontonotes
```

## Analysis

```bash
python -m analysis.error_analysis --predictions results/bert_ce/predictions_conll2003_test.json
python -m analysis.confusion_matrix --predictions results/bert_ce/predictions_conll2003_test.json
python -m analysis.cross_domain_eval --models_dir results/ --output results/tables/cross_domain.csv
```

## Demo

```bash
python demo/app.py --model results/deberta_crf
```

## Project Layout

See `CLAUDE.md`.
