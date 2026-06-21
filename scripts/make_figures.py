"""Generate all report figures from the CSVs in experiments/ and results/tables/.

Run from repo root:  python3 scripts/make_figures.py
Writes PNGs to results/figures/.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
PALETTE = sns.color_palette("colorblind")


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------
# Fig 1: Entity-type distribution across the three datasets (train splits / test).
# Counts computed once from the loaders and hard-coded here to avoid a network
# dependency at figure-build time. CoNLL train entity counts are exact.
# WNUT-17 / OntoNotes test counts are from the mapped label space.
# --------------------------------------------------------------------------
def fig_entity_distribution():
    # CoNLL-2003 TRAIN entity counts (exact, from datasets loader)
    # Exact CoNLL-2003 entity counts (B- tags) per split, from the datasets loader.
    types = ["PER", "LOC", "ORG", "MISC"]
    counts = {
        "Train":      {"PER": 6600, "LOC": 7140, "ORG": 6321, "MISC": 3438},
        "Validation": {"PER": 1842, "LOC": 1837, "ORG": 1341, "MISC": 922},
        "Test":       {"PER": 1617, "LOC": 1668, "ORG": 1661, "MISC": 702},
    }
    splits = list(counts.keys())

    x = np.arange(len(types))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, s in enumerate(splits):
        vals = [counts[s][t] for t in types]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=s, color=PALETTE[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(types)
    ax.set_ylabel("Number of entities")
    ax.set_title("CoNLL-2003 entity-type distribution across splits")
    ax.set_ylim(0, 7900)
    ax.legend(title="Split")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "entity_distribution.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 2: Backbone x decoder F1 grouped bars (from backbone_comparison.csv).
# --------------------------------------------------------------------------
def fig_backbone_decoder():
    rows = read_csv(os.path.join(EXP, "backbone_comparison.csv"))
    # rows: Method,BERT,DeBERTa,ELECTRA,RoBERTa
    methods = [r["Method"] for r in rows]  # ce, fl, crf
    backbones = ["BERT", "RoBERTa", "DeBERTa", "ELECTRA"]
    label_map = {"ce": "CE", "fl": "Focal", "crf": "CRF"}

    x = np.arange(len(backbones))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for i, m in enumerate(methods):
        r = next(rr for rr in rows if rr["Method"] == m)
        vals = [float(r[b]) for b in backbones]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=label_map.get(m, m),
                      color=PALETTE[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(backbones)
    ax.set_ylabel("Test F1")
    ax.set_ylim(85, 94)
    ax.set_title("CoNLL-2003 test F1 by backbone and decoder/loss")
    ax.legend(title="Decoder / Loss", ncol=3, loc="lower center")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "backbone_decoder_f1.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 3a: Gamma sensitivity (gamma_sensitivity.csv).
# Fig 3b: Alpha-weighting scheme (ablation_focal_loss_alpha.csv).
# --------------------------------------------------------------------------
def fig_focal_ablations():
    g = read_csv(os.path.join(EXP, "gamma_sensitivity.csv"))
    a = read_csv(os.path.join(EXP, "ablation_focal_loss_alpha.csv"))
    backbones = [r["Backbone"] for r in g]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # gamma lines
    gammas = ["Gamma1", "Gamma2", "Gamma3"]
    gx = [1, 2, 3]
    for i, r in enumerate(g):
        vals = [float(r[k]) for k in gammas]
        ax1.plot(gx, vals, marker="o", label=r["Backbone"], color=PALETTE[i])
    ax1.set_xticks(gx)
    ax1.set_xlabel(r"Focal $\gamma$")
    ax1.set_ylabel("Test F1")
    ax1.set_title(r"Focal-loss $\gamma$ sensitivity (no $\alpha$)")
    ax1.legend(fontsize=8)

    # alpha scheme grouped bars
    schemes = ["Focal+InverseAlpha", "Focal+NoAlpha", "Focal+SqrtAlpha"]
    scheme_lbl = ["Inverse-freq", "No-alpha", "Sqrt-inverse"]
    x = np.arange(len(backbones))
    width = 0.25
    for i, s in enumerate(schemes):
        vals = [float(r[s]) for r in a]
        ax2.bar(x + (i - 1) * width, vals, width, label=scheme_lbl[i], color=PALETTE[i])
    ax2.set_xticks(x)
    ax2.set_xticklabels(backbones)
    ax2.set_ylabel("Test F1")
    ax2.set_ylim(85, 93)
    ax2.set_title(r"Focal-loss $\alpha$-weighting scheme")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "focal_ablations.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 4: DeBERTa-CRF confusion matrix heatmap (confusion_matrix_deberta_crf_conll2003.csv).
# --------------------------------------------------------------------------
def fig_confusion():
    path = os.path.join(EXP, "error_analysis_conll2003",
                        "confusion_matrix_llm_few_shot_conll2003.csv")
    rows = read_csv(path)
    labels = ["PER", "LOC", "ORG", "MISC", "NONE"]
    # first column header is 'gold\\pred'
    key = list(rows[0].keys())[0]
    mat = np.array([[int(r[c]) for c in labels] for r in rows])

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, cbar=True, ax=ax,
                annot_kws={"fontsize": 9})
    ax.set_xlabel("Predicted type")
    ax.set_ylabel("Gold type")
    ax.set_title("LLM few-shot entity-type confusion (CoNLL-2003 test)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "confusion_llm_few_shot.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 5: Cross-domain F1 drop (cross_domain.csv) — CoNLL vs OntoNotes per model.
# --------------------------------------------------------------------------
def fig_cross_domain():
    rows = read_csv(os.path.join(EXP, "cross_domain_full.csv"))
    rows = [r for r in rows if r.get("wnut_f1") and r.get("onto_f1")]  # drop ELECTRA (no cross-domain preds)
    models = [r["model"] for r in rows]
    conll = [float(r["conll_f1"]) for r in rows]
    wnut = [float(r["wnut_f1"]) for r in rows]
    onto = [float(r["onto_f1"]) for r in rows]

    x = np.arange(len(models))
    width = 0.27
    fig, ax = plt.subplots(figsize=(11.0, 4.4))
    ax.bar(x - width, conll, width, label="CoNLL-2003 (in-domain)", color=PALETTE[0])
    ax.bar(x, onto, width, label="OntoNotes (zero-shot)", color=PALETTE[2])
    ax.bar(x + width, wnut, width, label="WNUT-17 (zero-shot)", color=PALETTE[3])
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("F1")
    ax.set_ylim(35, 95)
    ax.set_title("In-domain vs zero-shot cross-domain F1")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cross_domain_drop.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 6: Encoder (DeBERTa-CRF) vs LLM (gpt-5.4-mini) per dataset
#        (deberta_crf_llm_results.csv).
# --------------------------------------------------------------------------
def fig_encoder_vs_llm():
    rows = read_csv(os.path.join(EXP, "deberta_crf_llm_results.csv"))
    datasets = ["conll2003", "wnut17", "ontonotes"]
    ds_lbl = ["CoNLL-2003", "WNUT-17", "OntoNotes"]

    def get(ds, method):
        for r in rows:
            if r["dataset"] == ds and r["method"] == method:
                return float(r["f1"])
        return None

    series = {
        "DeBERTa-CRF (fine-tuned)": [get(d, "baseline") for d in datasets],
        "LLM zero-shot": [get(d, "zero_shot") for d in datasets],
        "LLM few-shot": [get(d, "few_shot") for d in datasets],
    }
    x = np.arange(len(datasets))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=PALETTE[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_lbl)
    ax.set_ylabel("F1")
    ax.set_ylim(40, 100)
    ax.set_title("Fine-tuned encoder vs LLM (gpt-5.4-mini)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "encoder_vs_llm.png"), dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------
# Fig 7: BIO vs BIOES for DeBERTa (deberta_bio_vs_bioes.csv).
# --------------------------------------------------------------------------
def fig_bio_vs_bioes():
    rows = read_csv(os.path.join(EXP, "deberta_bio_vs_bioes.csv"))
    decoders = [r["decoder"] for r in rows]
    bio = [float(r["bio_test_f1"]) for r in rows]
    bioes = [float(r["bioes_test_f1"]) for r in rows]
    x = np.arange(len(decoders))
    width = 0.38
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.bar(x - width / 2, bio, width, label="BIO", color=PALETTE[0])
    ax.bar(x + width / 2, bioes, width, label="BIOES", color=PALETTE[2])
    for i in range(len(decoders)):
        ax.text(x[i] - width / 2, bio[i] + 0.2, f"{bio[i]:.1f}", ha="center", fontsize=8)
        ax.text(x[i] + width / 2, bioes[i] + 0.2, f"{bioes[i]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(decoders)
    ax.set_ylabel("Test F1")
    ax.set_ylim(85, 95)
    ax.set_title("DeBERTa-v3: BIO vs BIOES tagging scheme")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bio_vs_bioes.png"), dpi=200)
    plt.close(fig)


def main():
    # fig_entity_distribution()
    # fig_backbone_decoder()
    # fig_focal_ablations()
    # fig_confusion()
    fig_cross_domain()
    # fig_encoder_vs_llm()
    # fig_bio_vs_bioes()
    print(f"[make_figures] wrote figures to {FIG}")
    for f in sorted(os.listdir(FIG)):
        if f.endswith(".png"):
            print("  -", f)


if __name__ == "__main__":
    main()
