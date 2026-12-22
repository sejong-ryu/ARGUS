# ARGUS

This repository contains the implementation of our paper:

> **Beyond Uniform Detection: Adaptive Hallucination Detection for RAG Across Response Regimes**
>
> [![Paper](https://img.shields.io/badge/Paper-NeurIPS2026-brightgreen)](https://openreview.net/forum?id=3Bp2vd7ixA)
>
> Jungwuk Park\*†, Sejong Ryu\*, Jy-yong Sohn, Jaekyun Moon
>
> \* Equal contribution, † Corresponding author

## Problem & Motivation

Even when retrieved documents contain accurate and relevant evidence, LLMs can still hallucinate. Most existing hallucination detectors for retrieval-augmented generation (RAG) apply a uniform detection strategy, overlooking differences between response regimes.

- **Short-form QA — candidate misselection:** The model may select the wrong answer among context-relevant candidates while remaining broadly grounded in the retrieved evidence.
- **Long-form generation — gradual drift:** As generation proceeds, the model may increasingly rely on its previous outputs and parametric knowledge, producing fluent but unsupported content.

<p align="center">
  <img src="figures/QA_example.png" alt="Examples of hallucination in short-form QA and long-form generation" width="100%">
</p>

*Figure 1. Hallucination manifests differently across short- and long-form responses.* ([PDF](figures/QA_example.pdf))

This difference leads to a **regime-dependent signal reversal**: likelihood-based detectors are more informative for short-form responses, while detectors based on context–knowledge conflict are more informative for long-form responses. A uniform detection strategy is therefore insufficient.

<p align="center">
  <img src="figures/motivation_chart.png" alt="AUROC comparison of Perplexity, ReDeEP, LUMINA, and ARGUS across response regimes" width="480">
</p>

*Figure 2. Detection performance across short- and long-form RAG settings.* ([PDF](figures/motivation_chart.pdf))

## ARGUS

We propose **ARGUS**, a training-free hallucination detector that adapts to the response regime by combining two complementary signals through length-based weighting.

<p align="center">
  <img src="figures/Framework_figure_v4.png" alt="ARGUS framework for adaptive hallucination detection" width="100%">
</p>

*Figure 3. Overview of the ARGUS framework.* ([PDF](figures/Framework_figure_v4.pdf))

ARGUS consists of:

- **Bidirectional likelihood:** combines forward generation likelihood with a backward consistency check based on reasoning generated after the response.
- **Context–knowledge conflict:** measures the directional alignment of context-grounding and internal-knowledge contributions in hidden-state space.
- **Adaptive length-based weighting:** uses response length as a proxy to emphasize the more informative signal for each response regime.

ARGUS is evaluated on eight benchmarks, spanning six short-form open-book QA datasets (HotpotQA, TriviaQA, SearchQA, SQuAD, NewsQA, and NQ) and two long-form benchmarks (RAGTruth and Dolly (AC)).

## Project Structure

```
ARGUS/
├── figures/          # Paper figures (PDF originals and PNG previews)
│   ├── QA_example.pdf
│   ├── QA_example.png
│   ├── motivation_chart.pdf
│   ├── motivation_chart.png
│   ├── Framework_figure_v4.pdf
│   └── Framework_figure_v4.png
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

## Installation

```bash
conda env create -f argus.yaml
conda activate argus
```

Depending on the model and dataset, you may need to obtain access to the corresponding model weights and dataset files before running detection. Follow the dataset paths in the project structure above.

## Usage

Before running, set `PROJECT_ROOT` in the corresponding shell script to the absolute path of your local ARGUS repository. Run the shell commands from the repository root.

### QA-based Detection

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

### RAG-based Detection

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

## Evaluation

After running detection, use the Jupyter notebooks to evaluate the detection scores. Set the notebook variables to match the model, dataset, and hyperparameters used during detection. The notebooks report metrics such as AUROC, F1, and accuracy.

### QA Evaluation

Open `evals/QAs/ARGUS.ipynb` and update the following variables:

```python
dataset = 'HotpotQA'
model_name = 'llama-2-7b-hf'
layer = 32
gen = 20
topk = 3
```

### RAG Evaluation

Open `evals/RAGs/ARGUS.ipynb` and update the following variables:

```python
dataset = 'RAGTruth'
model_name = 'llama-2-7b-chat-hf'
layer = 32
gen = 20
topk = 3
```

Both notebooks output individual detection signals (likelihood, bidirectional likelihood, and conflict scores) along with the final combined ARGUS score.

## Paper Settings

The main experiments use Llama 2 (7B and 13B) and Llama 3 (8B), with base models for short-form QA and instruction-tuned variants for long-form RAG. The paper uses the following fixed settings:

| Hyperparameter | Value |
| --- | ---: |
| Top-K for bidirectional likelihood | 3 |
| Reasoning generation budget | 20 tokens |
| Transformer layers for conflict scoring | Bottom 32 |
| Adaptive weighting transition length | 10 |

The paper reports AUROC, AUPRC, and F1. See the paper for the full experimental setup, threshold selection protocol, and per-dataset results.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{park2026argus,
  title     = {Beyond Uniform Detection: Adaptive Hallucination Detection for RAG Across Response Regimes},
  author    = {Park, Jungwuk and Ryu, Sejong and Sohn, Jy-yong and Moon, Jaekyun},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
