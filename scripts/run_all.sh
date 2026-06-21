#!/usr/bin/env bash
# Train enabled models sequentially, then run cross-domain evaluation.
set -e

cd "$(dirname "$0")/.."

CONFIGS=(
  # configs/bert_ce.yaml
  # configs/bert_fl.yaml
  # configs/bert_crf.yaml
  # configs/roberta_ce.yaml
  # configs/roberta_fl.yaml
  # configs/roberta_crf.yaml
  # configs/deberta_ce.yaml
  # configs/deberta_fl.yaml
  # configs/deberta_crf.yaml
  # configs/electra_ce.yaml
  # configs/electra_fl.yaml
  # configs/electra_crf.yaml
  # configs/bert_fl_no_alpha.yaml
  # configs/roberta_fl_no_alpha.yaml
  # configs/deberta_fl_no_alpha.yaml
  # configs/electra_fl_no_alpha.yaml
  # configs/bert_fl_sqrt_alpha.yaml
  # configs/roberta_fl_sqrt_alpha.yaml
  # configs/deberta_fl_sqrt_alpha.yaml
  # configs/electra_fl_sqrt_alpha.yaml
  # configs/bert_fl_no_alpha_gamma1.yaml
  # configs/deberta_fl_no_alpha_gamma1.yaml
  # configs/electra_fl_no_alpha_gamma1.yaml
  # configs/roberta_fl_no_alpha_gamma1.yaml
  # configs/bert_fl_no_alpha_gamma3.yaml
  # configs/deberta_fl_no_alpha_gamma3.yaml
  # configs/electra_fl_no_alpha_gamma3.yaml
  # configs/roberta_fl_no_alpha_gamma3.yaml
  configs/deberta_ce_bioes.yaml
  configs/deberta_fl_bioes.yaml
  configs/deberta_crf_bioes.yaml
)

for cfg in "${CONFIGS[@]}"; do
  echo "================================================"
  echo "Training: $cfg"
  echo "================================================"
  python3 scripts/train.py --config "$cfg"
done

# echo "================================================"
# echo "Cross-domain evaluation"
# echo "================================================"
# python3 -m analysis.cross_domain_eval --models_dir results/ --output results/tables/cross_domain.csv
