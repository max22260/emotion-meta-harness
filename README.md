# 🧠 Emotion Meta-Harness

A **fully autonomous, self-improving ML research system** for multi-class emotion classification. Inspired by Meta-Harness research — the system trains, evaluates, analyzes its own failures with an LLM agent, generates improved hyperparameters, and re-trains in a closed loop. No human intervention required.

---

## 🏗️ Architecture

```
Train → Evaluate → Save Artefacts → LLM Analysis → Update Config → Retrain → Repeat
```

```
emotion-meta-harness/
├── main.py             ← Orchestration loop (entry point)
├── train.py            ← Model training (focal loss, class weights, fp16)
├── evaluate.py         ← Artefact saving + baseline runner
├── llm_agent.py        ← LLM-driven hyperparameter optimization agent
├── data_loader.py      ← DAIR-AI Emotion loader + synthetic fallback
├── metrics.py          ← Accuracy, macro-F1, confusion matrix, curves
├── utils.py            ← Logging, seeding, JSON I/O, experiment dirs
├── config.json         ← Mutable experiment configuration
├── requirements.txt    ← Python dependencies
└── experiments/
    ├── exp_001/
    │   ├── config.json
    │   ├── results.json
    │   ├── confusion_matrix.png
    │   ├── classification_report.txt
    │   ├── misclassified_samples.csv
    │   ├── training_curves.png
    │   └── llm_suggestions.json
    ├── exp_002/
    │   └── ...
    └── loop_summary.csv
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your LLM API key (optional — heuristic fallback works without one)

```bash
# Anthropic Claude (recommended)
export ANTHROPIC_API_KEY="sk-ant-..."

# OR OpenAI
export OPENAI_API_KEY="sk-..."
```

### 3. Run the meta-loop

```bash
# Default: 5 iterations, heuristic agent
python main.py

# Use Claude as the LLM agent
python main.py --backend anthropic

# Use OpenAI GPT-4o-mini
python main.py --backend openai

# Use local Ollama (requires: ollama serve && ollama pull qwen2.5:7b)
python main.py --backend ollama

# Run baseline comparison first (DistilBERT + RoBERTa × 3 seeds)
python main.py --baselines --backend anthropic

# Custom number of iterations
python main.py --experiments 8 --backend anthropic

# Print summary of completed experiments
python main.py --summary
```

---

## 🖥️ Google Colab

```python
# Cell 1 — Install
!pip install torch transformers datasets scikit-learn matplotlib seaborn anthropic tqdm accelerate evaluate

# Cell 2 — Clone or upload project files, then:
import os
os.chdir("/content/emotion-meta-harness")

# Cell 3 — Set API key (for LLM agent)
import os
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."   # or leave blank for heuristic

# Cell 4 — Run
!python main.py --experiments 3 --backend anthropic
```

---

## ⚙️ Configuration (`config.json`)

| Key | Default | Description |
|-----|---------|-------------|
| `model_name` | `distilbert-base-uncased` | HuggingFace model ID |
| `learning_rate` | `2e-5` | Initial LR (updated by LLM each iteration) |
| `batch_size` | `16` | Training batch size |
| `epochs` | `3` | Training epochs per loop |
| `loss` | `cross_entropy` | `cross_entropy` / `focal_loss` / `label_smoothing` |
| `class_weights` | `false` | Inverse-frequency class weighting |
| `augmentation` | `none` | `none` / `synonym_replace` / `eda` |
| `optimizer` | `adamw` | `adamw` / `adam` / `sgd` |
| `scheduler` | `linear` | `linear` / `cosine` / `constant` |
| `dropout` | `0.1` | Dropout probability |
| `warmup_ratio` | `0.1` | Fraction of steps used for LR warmup |
| `seed` | `42` | Random seed (fixed per experiment for reproducibility) |
| `max_seq_length` | `128` | Tokenizer max length |
| `fp16` | `false` | Mixed-precision training (CUDA only) |
| `llm_backend` | `heuristic` | `anthropic` / `openai` / `ollama` / `heuristic` |
| `llm_model` | `claude-sonnet-4-20250514` | Model string for the chosen backend |
| `max_experiments` | `5` | Number of auto-loop iterations |
| `baseline_models` | `[distilbert, roberta]` | Models for baseline comparison |
| `baseline_seeds` | `[42, 123, 456]` | Seeds for multi-run baseline |

---

## 📊 Saved Artefacts (per experiment)

| File | Description |
|------|-------------|
| `results.json` | All metrics, config snapshot, training history |
| `config.json` | Exact config used for this run |
| `confusion_matrix.png` | Raw + normalised confusion matrix |
| `classification_report.txt` | Per-class precision, recall, F1 |
| `misclassified_samples.csv` | All misclassified test samples |
| `training_curves.png` | Train/val loss + val metric curves |
| `llm_suggestions.json` | Raw + validated LLM hyperparameter suggestions |

---

## 🤖 LLM Agent Backends

### Anthropic (Claude)
```json
{"llm_backend": "anthropic", "llm_model": "claude-sonnet-4-20250514"}
```
Requires `ANTHROPIC_API_KEY` environment variable.

### OpenAI
```json
{"llm_backend": "openai", "llm_model": "gpt-4o-mini"}
```
Requires `OPENAI_API_KEY` environment variable.

### Ollama (local, free)
```bash
ollama serve
ollama pull qwen2.5:7b   # or llama3.2, mistral, etc.
```
```json
{"llm_backend": "ollama", "llm_model": "qwen2.5:7b"}
```

### Heuristic (no API, always works)
```json
{"llm_backend": "heuristic"}
```
Rule-based agent: detects class imbalance, underfitting, overfitting and applies structured fixes.

---

## 🧪 Baseline Comparison

Run with `--baselines` to automatically evaluate DistilBERT and RoBERTa across 3 seeds:

```bash
python main.py --baselines --experiments 0
```

Saves:
- `experiments/baseline_all_runs.csv` — raw per-run results
- `experiments/baseline_summary.csv` — mean ± std per model

Example output:
```
model                   mean_acc  std_acc  mean_f1  std_f1
distilbert-base-uncased    0.923    0.004    0.921   0.005
roberta-base               0.934    0.003    0.933   0.004
```

---

## 📈 Evaluation Metrics

- **Accuracy** — fraction of correct predictions
- **Macro-F1** — unweighted mean F1 across all 6 emotion classes
- **Per-class F1** — individual F1 for: sadness, joy, love, anger, fear, surprise
- **Confusion Matrix** — visualised as raw counts and normalised heatmaps

---

## 🔁 How the Meta-Loop Works

```
╔══════════════════════════════════════════════════════╗
║  1. Load config.json                                  ║
║  2. Train model (DistilBERT / RoBERTa)               ║
║  3. Evaluate on test set                             ║
║  4. Save: results.json, confusion_matrix.png,        ║
║          classification_report.txt,                  ║
║          misclassified_samples.csv                   ║
║  5. Send results + history to LLM agent              ║
║  6. LLM returns STRICT JSON suggestions:             ║
║     {"learning_rate": 1e-5, "loss": "focal_loss"...} ║
║  7. Validate + sanitize suggestions                  ║
║  8. Update config.json                               ║
║  9. Repeat from step 1                               ║
╚══════════════════════════════════════════════════════╝
```

---

## 🔬 Research Design

- **Reproducible**: fixed seeds, exact config snapshot saved per experiment
- **Modular**: each component (data, train, eval, agent) is independently testable
- **Ablation-ready**: swap loss functions, augmentation, optimizers via config
- **Fair evaluation**: best checkpoint (val F1) evaluated on held-out test set
- **Trend-aware**: LLM agent receives last 3 experiments for trajectory analysis
- **Safe**: LLM suggestions are validated and clamped before applying

---

## 📦 Dataset

**DAIR-AI Emotion** (Saravia et al., 2018)  
- 6 classes: sadness, joy, love, anger, fear, surprise  
- ~16,000 training / 2,000 val / 2,000 test  
- Automatically downloaded from HuggingFace Hub  
- Synthetic fallback dataset provided for offline environments

---

## 📝 Citation

```bibtex
@misc{emotion-meta-harness,
  title  = {Emotion Meta-Harness: Autonomous Self-Improving Emotion Classification},
  year   = {2025},
  note   = {Inspired by Meta-Harness research on LLM-driven automated ML optimization}
}
```
