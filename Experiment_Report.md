# Google Teachable Machine Experiment Report: Recyclable Material Classification

This report documents the iterative training, dataset scaling, and batch evaluation of three image classification models trained in **Google Teachable Machine** to classify **Plastics**, **Metal**, and **Paper**.

---

## 1. Experiment Overview & Dataset Progression

| Model Version | Dataset Scope | Plastics (Train+Valid) | Metal (Train+Valid) | Paper (Train+Valid) | Total Uploaded | Held-out Test Images |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Model 1** | Original single-source dataset (`*.coco`) | 90 | 89 | 89 | 268 | 32 |
| **Model 2** | Original + same-source expansion (`First_n_Second_DataSet`) | 180 | 135 | 135 | 450 | 50 |
| **Model 3** | All combined sources (`First_n_Second_DataSet` + `*_DataTuning.coco`) | 271 | 226 | 198 | 695 | 105 |

> **Note:** Google Teachable Machine automatically holds out **15%** of uploaded samples per class for its internal validation metrics, and trains on the remaining **85%**. All `test` splits were kept strictly separate and evaluated locally using `batch_test.py`.

---

## 2. Cross-Model Performance Comparison

| Metric | Model 1 (32 test) | Model 2 (50 test) | Model 3 (105 test) |
| :--- | :---: | :---: | :---: |
| **Plastics Test Accuracy** | 90.00% (9/10) | **95.00%** (19/20) | 86.21% (25/29) |
| **Metal Test Accuracy** | **90.91%** (10/11) | 80.00% (12/15) | 87.50% (21/24) |
| **Paper Test Accuracy** | 90.91% (10/11) | **100.00%** (15/15) | 96.15% (50/52) |
| **Overall Test Accuracy** | **90.62%** (29/32) | **92.00%** (46/50) | **91.43%** (96/105) |

---

## 3. Model 1 — Baseline (Single-Source Dataset)

### Training Dataset
* **Plastics:** 90 images
* **Metal:** 89 images
* **Paper:** 89 images

### Teachable Machine Internal Validation (15% Split)

| Class | Validation Accuracy | Validation Samples |
| :--- | :---: | :---: |
| **Plastics** | 0.93 | 14 |
| **Metal** | 0.86 | 14 |
| **Paper** | 0.86 | 14 |

![Model 1 Training Accuracy](Model_TrainingMatrices/Model1_Training_Accuracy.png)

![Model 1 Training Confusion Matrix](Model_TrainingMatrices/Model1_Training_ConfusionMatrix.png)

### Held-Out Batch Testing Results (32 Images)

| Class | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| **Plastics** | 9 / 10 | 90.00% |
| **Metal** | 10 / 11 | 90.91% |
| **Paper** | 10 / 11 | 90.91% |
| **Overall** | **29 / 32** | **90.62%** |

#### Testing Confusion Matrix (rows = true, columns = predicted)

| True \ Pred | Plastics | Metal | Paper |
| :--- | :---: | :---: | :---: |
| **Plastics** | 9 | 1 | 0 |
| **Metal** | 0 | 10 | 1 |
| **Paper** | 1 | 0 | 10 |

---

## 4. Model 2 — Same-Source Dataset Expansion (`First_n_Second_DataSet`)

### Training Dataset
* **Plastics:** 180 images
* **Metal:** 135 images
* **Paper:** 135 images

### Teachable Machine Internal Validation (15% Split)

| Class | Validation Accuracy | Validation Samples |
| :--- | :---: | :---: |
| **Plastics** | 0.81 | 27 |
| **Metal** | 0.95 | 21 |
| **Paper** | 1.00 | 21 |

![Model 2 Training Accuracy](Model_TrainingMatrices/Model2_Training_Accuracy.png)

![Model 2 Training Confusion Matrix](Model_TrainingMatrices/Model2_Training_ConfusionMatrix.png)

### Held-Out Batch Testing Results (50 Images)

| Class | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| **Plastics** | 19 / 20 | 95.00% |
| **Metal** | 12 / 15 | 80.00% |
| **Paper** | 15 / 15 | 100.00% |
| **Overall** | **46 / 50** | **92.00%** |

#### Testing Confusion Matrix (rows = true, columns = predicted)

| True \ Pred | Plastics | Metal | Paper |
| :--- | :---: | :---: | :---: |
| **Plastics** | 19 | 1 | 0 |
| **Metal** | 2 | 12 | 1 |
| **Paper** | 0 | 0 | 15 |

---

## 5. Model 3 — Combined Multi-Source Dataset (`First_n_Second_DataSet` + `*_DataTuning.coco`)

### Training Dataset
* **Plastics:** 271 images
* **Metal:** 226 images
* **Paper:** 198 images

### Teachable Machine Internal Validation (15% Split)

| Class | Validation Accuracy | Validation Samples |
| :--- | :---: | :---: |
| **Plastics** | 0.90 | 41 |
| **Metal** | 0.79 | 34 |
| **Paper** | 0.97 | 30 |

![Model 3 Training Accuracy](Model_TrainingMatrices/Model3_Training_Accuracy.png)

![Model 3 Training Confusion Matrix](Model_TrainingMatrices/Model3_Training_ConfusionMatrix.png)

### Held-Out Batch Testing Results (105 Images)

| Class | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| **Plastics** | 25 / 29 | 86.21% |
| **Metal** | 21 / 24 | 87.50% |
| **Paper** | 50 / 52 | 96.15% |
| **Overall** | **96 / 105** | **91.43%** |

#### Testing Confusion Matrix (rows = true, columns = predicted)

| True \ Pred | Plastics | Metal | Paper |
| :--- | :---: | :---: | :---: |
| **Plastics** | 25 | 3 | 1 |
| **Metal** | 1 | 21 | 2 |
| **Paper** | 1 | 1 | 50 |

---

## 6. Key Observations & Takeaways

1. **Consistent Scaling Within the Same Source (Model 1 → Model 2):**
   Doubling the dataset from the same source raised overall held-out test accuracy from **90.62%** to **92.00%**, with **Paper** reaching **100.00% (15/15)** and **Plastics** reaching **95.00% (19/20)**.
2. **Multi-Source Generalization (Model 3):**
   Combining all available sources (`First_n_Second_DataSet` + `*_DataTuning.coco`) expanded the test evaluation to **105 images** across different backgrounds and lighting conditions. Model 3 maintained **91.43% (96/105)** overall accuracy, improved **Metal** from **80.00%** (Model 2) to **87.50%**, and achieved **96.15% (50/52)** on **Paper**.
3. **Remaining Error Pattern:**
   The most frequent confusion across all three models is between **Plastics** and **Metal** (reflective surfaces and lighting highlights), which accounts for 4 of the 9 misses in Model 3.

---

## 7. Reproducing the Batch Evaluation

All held-out test evaluations in this report were generated using `batch_test.py`:

```powershell
# Evaluate Model 3 on the full combined test suite (105 images)
.\.venv\Scripts\python.exe batch_test.py

# Evaluate Model 2 on the First_n_Second_DataSet test suite (50 images)
.\.venv\Scripts\python.exe batch_test.py --model-name 2_keras_model.h5 --suite first_n_second

# Evaluate Model 1 on the original test suite (32 images)
.\.venv\Scripts\python.exe batch_test.py --model-name keras_model.h5 --suite original
```
