# Automated Waste Classification Using Google Teachable Machine

Image classification experiment for sorting recyclable waste into **Plastics**, **Metal**, and **Paper** using models trained in [Google Teachable Machine](https://teachablemachine.withgoogle.com/) and batch-evaluated locally with TensorFlow/Keras.

---

## Repository Structure

```text
GoogleTeachableMachine_Exercise/
├── datasets/
│   ├── primary_source/          # Combined same-source dataset (Plastics, Metal, Paper)
│   │   ├── Plastics/            # train (140), valid (40), test (20)
│   │   ├── Metal/               # train (105), valid (30), test (15)
│   │   └── Paper/               # train (105), valid (30), test (15)
│   └── secondary_source/        # Additional different-source COCO datasets
│       ├── Plastics.coco/       # train (82), valid (9), test (9)
│       ├── Metal.coco/          # train (86), valid (5), test (9)
│       └── Paper.coco/          # train (63), test (37)
├── models/                      # Exported Teachable Machine Keras models
│   ├── keras_model.h5           # Model 1 (initial same-source subset)
│   ├── 2_keras_model.h5         # Model 2 (full primary_source dataset)
│   ├── 3_keras_model.h5         # Model 3 (primary_source + secondary_source)
│   └── labels.txt               # Class index mapping (0 Plastics, 1 Metal, 2 Paper)
├── results/
│   ├── training_matrices/       # Teachable Machine validation accuracy & confusion matrix screenshots
│   └── testing_metrics.txt      # Raw batch testing summary logs
├── batch_test.py                # CLI script for batch evaluation on test splits
├── Experiment_Report.md         # Full experiment report with tables and figures
└── .gitignore
```

---

## Setup

Create a Python virtual environment (Python 3.12 recommended) and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install tensorflow tf-keras pillow numpy
```

---

## Running Batch Evaluation

`batch_test.py` evaluates an exported `.h5` model against the held-out `test` splits and prints per-image predictions, per-class accuracy, overall accuracy, and a confusion matrix.

```powershell
# Default: evaluate Model 3 (models/3_keras_model.h5) on the combined test suite (105 images)
.\.venv\Scripts\python.exe batch_test.py

# Evaluate Model 3 on primary (50) and secondary (55) suites separately
.\.venv\Scripts\python.exe batch_test.py --suite all

# Evaluate Model 2 on the primary_source test suite (50 images)
.\.venv\Scripts\python.exe batch_test.py --model-name 2_keras_model.h5 --suite primary

# Evaluate Model 1 on the primary_source test suite
.\.venv\Scripts\python.exe batch_test.py --model-name keras_model.h5 --suite primary
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model-dir` | `models` | Directory containing the `.h5` model and `labels.txt` |
| `--model-name` | `3_keras_model.h5` | Model filename inside `--model-dir` |
| `--suite` | `combined` | Test suite to run: `primary`, `secondary`, `combined`, or `all` |

---

## Model Summary

| Model | File | Training Scope | Held-Out Test Accuracy |
| :--- | :--- | :--- | :---: |
| **Model 1** | `models/keras_model.h5` | Initial same-source subset (268 images) | **90.62%** (29/32) |
| **Model 2** | `models/2_keras_model.h5` | Full `primary_source` (450 images) | **92.00%** (46/50) |
| **Model 3** | `models/3_keras_model.h5` | `primary_source` + `secondary_source` (695 images) | **91.43%** (96/105) |

For full per-class metrics, confusion matrices, and Teachable Machine validation screenshots, see [Experiment_Report.md](Experiment_Report.md).
