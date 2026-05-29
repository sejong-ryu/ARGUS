# Project Structure

```
ARGUS/
├── src_QAs/          # QA-based hallucination detection (open-book QA)
├── src_RAGs/         # RAG-based hallucination detection
├── evals/            # Evaluation notebooks
│   ├── QAs/
│   └── RAGs/
├── datasets/
│   ├── RAGTruth/     # RAGTruth benchmark (response.jsonl, source_info.jsonl)
│   └── validation/   # HotpotQA validation set (.parquet)
└── argus.yaml        # Conda environment specification
```

# Installation

```bash
conda env create -f argus.yaml
conda activate argus
```

# Running

Before running, set `PROJECT_ROOT` in the shell script to your local project path.

## QA-based Detection

```bash
bash src_QAs/ARGUS.sh
```

Or run directly:

```bash
cd src_QAs

python ARGUS.py \
    --model meta-llama/Llama-2-7b-hf \
    --data HotpotQA \
    --mode test \
    --gen 20 \
    --seed 0 \
    --ratio 1.0 \
    --numk 3 \
    --layer 32
```

## RAG-based Detection

```bash
bash src_RAGs/ARGUS.sh
```

Or run directly:

```bash
cd src_RAGs

python ARGUS.py \
    --model_name llama2-7b \
    --dataset ragtruth \
    --mode test \
    --gen 20 \
    --seed 0 \
    --ratio 1.0 \
    --numk 3 \
    --layer 32
```

# Evaluation

After running detection, use the Jupyter notebooks to compute metrics (AUROC, F1, accuracy).

## QA Evaluation

Open `evals/QAs/ARGUS.ipynb` and update the following variables:

```python
dataset = 'HotpotQA'
model_name = 'llama-2-7b-hf'
layer = 32
gen = 20
topk = 3
```

## RAG Evaluation

Open `evals/RAGs/ARGUS.ipynb` and update the following variables:

```python
dataset = 'RAGTruth'
model_name = 'llama-2-7b-chat-hf'
layer = 32
gen = 20
topk = 3
```

Both notebooks output per-metric scores (likelihood, bi-directional likelihood, conflict scores) along with the final combined ARGUS score.
