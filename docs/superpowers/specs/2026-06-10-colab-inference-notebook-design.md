# Colab Inference Notebook Design

## Goal

Create a CLI-focused Google Colab notebook for running a fine-tuned NER checkpoint on one selected dataset and launching the existing Gradio demo for custom-text inference.

## Notebook Flow

1. Check GPU availability.
2. Mount Google Drive.
3. Configure editable `PROJECT_DIR` and `MODEL_DIR` values.
4. Change into the repository and install `requirements.txt`.
5. Point Hugging Face caches at Colab local storage.
6. Validate that the selected checkpoint contains `head_config.json`, `label_map.json`, `config_used.json`, and `pytorch_model.bin`.
7. Configure one dataset from `conll2003`, `wnut17`, or `ontonotes`.
8. Run `scripts/evaluate.py` with the selected checkpoint and dataset.
9. Save predictions under `results/inference/` in the synchronized project folder.
10. Optionally launch `demo/app.py` for custom-text inference.

## Architecture

The notebook remains a thin CLI wrapper around repository entry points. Dataset inference uses `scripts/evaluate.py`, while custom-text inference uses `demo/app.py`; the notebook does not duplicate model loading, token alignment, decoder selection, metrics, or entity extraction logic.

The user edits only `PROJECT_DIR`, `MODEL_DIR`, `DATASET`, and optional runtime parameters. Output filenames include the checkpoint name and dataset so runs from different models do not overwrite each other.

## Error Handling

Cells fail early with clear assertions when the repository, checkpoint, required checkpoint files, or dataset choice is invalid. The inference command creates `results/inference/` before execution and prints the resolved output path.

## Verification

- Parse the notebook as valid `nbformat` JSON.
- Compile all Python code cells after removing Colab magics and shell commands.
- Confirm the notebook contains the three supported datasets, checkpoint validation, the `scripts/evaluate.py` command, the `results/inference/` output path, and the `demo/app.py` command.

