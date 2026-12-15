# 📊 Model Evaluation Results & Performance Analysis

## 1. Overall Performance on Untouched Test Set (N = 1,943)

The trained transfer learning model was evaluated on the independent, untouched test split.

| Metric | Measured Value |
| :--- | :--- |
| **Overall Test Accuracy** | **98.61%** |
| **Test Categorical Loss** | **0.1087** |
| **Macro Average F1-Score** | **98.60%** |
| **Weighted Average F1-Score** | **98.61%** |

---

## 2. Per-Class Detailed Performance

| Class Name | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Apple Scab** | 96.53% | 99.21% | 97.85% | 504 |
| **Black Rot** | 99.60% | 99.20% | 99.40% | 497 |
| **Cedar Apple Rust** | 99.77% | 96.59% | 98.15% | 440 |
| **Healthy Leaf** | **98.81%** | **99.20%** | **99.01%** | 502 |

---

## 3. Healthy Class Protection & False Alarm Prevention

The primary objective was to ensure genuine healthy leaves are **not** mistakenly diagnosed as diseased:

- **Total Ground-Truth Healthy Samples**: 502
- **Correctly Identified Healthy**: 498
- **Misclassified as Diseased**: 4
- **Healthy Precision**: **98.81%**
- **Healthy Recall**: **99.20%**
- **Healthy F1-Score**: **99.01%**
- **Healthy False-Disease Rate**: **0.80%** (drastic reduction from the original broken mock baseline)

---

## 4. Confidence Analysis & Threshold Selection

- **Average Confidence on Correct Predictions**: **99.67%**
- **Average Confidence on Incorrect Predictions**: **81.75%**
- **Selected Decision Threshold**: **75.0%**

### Threshold Policy:
1. Predictions with maximum probability $\ge 75\%$ are reported with their diagnosed condition.
2. Predictions with maximum probability $< 75\%$ trigger a **Low Confidence / Unknown** advisory requesting a clearer photo, preventing false treatment application.
