# Colab Inference Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a Colab notebook that runs one fine-tuned checkpoint on one selected dataset, saves predictions to `results/inference/`, and optionally launches the existing Gradio demo.

**Architecture:** Build a thin notebook wrapper around `scripts/evaluate.py` and `demo/app.py`. Keep all model and dataset behavior in existing repository modules and limit notebook configuration to paths, dataset selection, and runtime parameters.

**Tech Stack:** Jupyter Notebook (`nbformat` 4), Google Colab, Python, PyTorch, Hugging Face Transformers/Datasets, Gradio.

---

### Task 1: Create The Colab Notebook

**Files:**
- Create: `notebooks/inference_colab.ipynb`

- [ ] **Step 1: Create notebook metadata and setup cells**

Add markdown and code cells for GPU inspection, Drive mounting, editable `PROJECT_DIR` and `MODEL_DIR`, repository validation, dependency installation, and local Hugging Face caches.

- [ ] **Step 2: Add checkpoint validation**

Validate these files before inference:

```python
required_files = [
    "head_config.json",
    "label_map.json",
    "config_used.json",
    "pytorch_model.bin",
]
missing = [name for name in required_files if not (MODEL_DIR / name).is_file()]
assert not missing, f"Checkpoint is incomplete; missing: {missing}"
```

- [ ] **Step 3: Add one-dataset inference configuration**

Use editable values and reject unsupported datasets:

```python
DATASET = "wnut17"
SPLIT = "test"
BATCH_SIZE = 32
assert DATASET in {"conll2003", "wnut17", "ontonotes"}
```

- [ ] **Step 4: Add CLI evaluation execution**

Create `results/inference/` and execute:

```python
output_path = PROJECT_DIR / "results" / "inference" / f"{MODEL_DIR.name}_{DATASET}_{SPLIT}.json"
command = [
    sys.executable,
    "scripts/evaluate.py",
    "--model", str(MODEL_DIR),
    "--dataset", DATASET,
    "--split", SPLIT,
    "--batch_size", str(BATCH_SIZE),
    "--output", str(output_path),
]
subprocess.run(command, cwd=PROJECT_DIR, check=True)
```

- [ ] **Step 5: Add optional Gradio launch**

Document and execute the existing demo command in a final cell:

```python
subprocess.run(
    [sys.executable, "demo/app.py", "--model", str(MODEL_DIR), "--share"],
    cwd=PROJECT_DIR,
    check=True,
)
```

### Task 2: Verify Notebook Structure

**Files:**
- Verify: `notebooks/inference_colab.ipynb`

- [ ] **Step 1: Parse notebook JSON**

Run:

```bash
python3 -c "import json; json.load(open('notebooks/inference_colab.ipynb'))"
```

Expected: exit code `0`.

- [ ] **Step 2: Validate notebook content**

Run a Python check that asserts the notebook includes:

```text
scripts/evaluate.py
demo/app.py
results/inference
conll2003
wnut17
ontonotes
head_config.json
```

Expected: print `notebook content verified`.

- [ ] **Step 3: Compile Python code cells**

Extract code cells, skip shell/magic lines beginning with `!` or `%`, and compile the remaining Python source with `compile(...)`.

Expected: print `code cells compile`.

- [ ] **Step 4: Run repository tests**

Run:

```bash
python3 -m pytest -q
```

Expected: all tests pass.

