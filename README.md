# 🍎 Apple Leaf Disease Detection – Multi-Language AI Web Application

An end-to-end Deep Learning and Computer Vision web application for diagnosing **Apple Leaf Diseases** from leaf imagery, featuring **Explainable AI (Grad-CAM)** and localized agricultural treatment recommendations in **English, Hindi (हिन्दी), and Telugu (తెలుగు)**.

\---

## 📌 Table of Contents

* [Project Overview](#-project-overview)
* [Problem Statement](#-problem-statement)
* [Key Objectives](#-key-objectives)
* [Dataset \& Classes](#-dataset--classes)
* [Model Architecture \& Pipeline](#-model-architecture--pipeline)
* [Training \& Optimization Methodology](#-training--optimization-methodology)
* [Evaluation Results \& Performance](#-evaluation-results--performance)
* [Healthy Leaf Protection \& Confidence Policy](#-healthy-leaf-protection--confidence-policy)
* [Project Directory Structure](#-project-directory-structure)
* [Installation \& Setup](#-installation--setup)
* [Running the Application](#-running-the-application)
* [CLI Inference with test\_model.py](#-cli-inference-with-test_modelpy)
* [Limitations \& Future Scope](#-limitations--future-scope)

\---

## 📖 Project Overview

Foliar diseases such as **Apple Scab**, **Black Rot**, and **Cedar Apple Rust** can devastate commercial apple orchards if left undetected. Traditional visual inspection by farmers is labor-intensive and prone to diagnostic error, particularly distinguishing early lesion onset from healthy variations or non-pathogenic leaf spots.

This project delivers a **production-ready transfer learning system** powered by **MobileNetV2** that delivers real-time diagnostic classification, transparent saliency heatmaps via **Grad-CAM**, and actionable agronomic remedies in regional languages.

\---

## ⚠️ Problem Statement \& Root Cause Analysis

### What Was Wrong With the Original Codebase?

1. **Broken Model Artifact**: The original `apple\\\_disease\\\_model.h5` was only a 134-byte Git LFS pointer text file rather than a trained neural network.
2. **Mock Model Fallback**: Due to the missing model weights, `app.py` silently defaulted to a Mock Model that produced pseudo-random predictions based on filename strings.
3. **Healthy Leaf Misclassification**: Because of the mock logic, genuine healthy leaf images were routinely misdiagnosed as diseased.
4. **Hardcoded Confidence**: The application showed static/fake confidence values (e.g., 85%) instead of genuine model output probabilities.
5. **Slow Startup**: Loading unoptimized dependencies at module import froze server startup.

### How Was It Resolved?

* The full 9,714-image Plant Pathology dataset was populated in `PAT/`.
* A real **MobileNetV2 Transfer Learning** model was trained using a two-stage training strategy with class weighting.
* Model artifacts were validated and saved as `model/apple\\\_disease\\\_model.keras` and `apple\\\_disease\\\_model.h5`.
* `app.py` was rebuilt with genuine inference, real Grad-CAM generation, leaf-presence validation, and data-backed confidence thresholding.
* The Mock Model was completely eliminated.

\---

## 🎯 Key Objectives

* Classify apple leaves into exactly 4 conditions:

  1. **Apple Scab** (*Venturia inaequalis*)
  2. **Black Rot** (*Botryosphaeria obtusa*)
  3. **Cedar Apple Rust** (*Gymnosporangium juniperi-virginianae*)
  4. **Healthy Leaf**
* Protect healthy leaves from false alarms (achieving $<1%$ false-disease rate).
* Provide Explainable AI via Grad-CAM activation mapping.
* Deliver multilingual treatment advice (precautions, fertilizers, and fungicides).
* Implement uncertainty rejection for non-leaf or low-confidence uploads.

\---

## 📊 Dataset \& Classes

The system is trained and evaluated on the **Plant Pathology dataset** located in `PAT/`:

|Class Name|Training Count|Test Count|Total Count|Percentage|
|-|:-:|:-:|:-:|:-:|
|**Apple Scab**|2,016|504|2,520|25.94%|
|**Black Rot**|1,987|497|2,484|25.57%|
|**Cedar Apple Rust**|1,760|440|2,200|22.65%|
|**Healthy Leaf**|2,008|502|2,510|25.84%|
|**Total**|**7,771**|**1,943**|**9,714**|**100.00%**|

* **Integrity**: 100% verified, 0 corrupted images.
* **Split**: 80% Train (6,217 images) / 20% Validation (1,554 images) from `PAT/train/`, and an independent untouched Test set of 1,943 images from `PAT/test/`.

\---

## 🧠 Model Architecture \& Pipeline

```
Raw Leaf Image
      │
      ▼
Bilinear Resize (224 × 224 × 3)
      │
      ▼
MobileNetV2 Normalization (Scaling to \\\[-1, 1])
      │
      ▼
MobileNetV2 Pretrained Backbone (ImageNet feature extraction)
      │
      ▼
Global Average Pooling 2D (1280 features)
      │
      ▼
Batch Normalization + Dropout (0.35)
      │
      ▼
Dense (256 units, ReLU, L2 regularization)
      │
      ▼
Batch Normalization + Dropout (0.20)
      │
      ▼
Dense (128 units, ReLU, L2 regularization)
      │
      ▼
Softmax Output (4 Class Probabilities)
```

\---

## ⚙️ Training \& Optimization Methodology

1. **Class Balancing**: Balanced class weighting applied during loss computation to guarantee equal gradient representation across classes.
2. **Two-Stage Training**:

   * **Stage 1 (Feature Extraction)**: Frozen backbone, classification head trained with Adam ($lr = 10^{-3}$) with EarlyStopping and ReduceLROnPlateau.
   * **Stage 2 (Fine-Tuning)**: Top 15 convolutional layers unfrozen, trained end-to-end with low learning rate ($lr = 10^{-5}$).
3. **Data Augmentation**: Horizontal flipping, small rotations ($\\pm 10%$), zooms ($\\pm 10%$), and contrast variations applied during training.

\---

## 📈 Evaluation Results \& Performance

Evaluated on the independent, untouched test set of **1,943 images**:

|Metric|Measured Value|
|-|-|
|**Overall Test Accuracy**|**98.61%**|
|**Test Categorical Loss**|**0.1087**|
|**Macro Average F1-Score**|**98.60%**|
|**Weighted Average F1-Score**|**98.61%**|

### Per-Class Detailed Performance Table

|Class Name|Precision|Recall|F1-Score|Support|
|-|:-:|:-:|:-:|:-:|
|**Apple Scab**|96.53%|99.21%|97.85%|504|
|**Black Rot**|99.60%|99.20%|99.40%|497|
|**Cedar Apple Rust**|99.77%|96.59%|98.15%|440|
|**Healthy Leaf**|**98.81%**|**99.20%**|**99.01%**|502|

Artifacts generated:

* `reports/classification\\\_report.txt`
* `reports/confusion\\\_matrix.png`
* `reports/training\\\_history.png`
* `reports/dataset\\\_report.txt`
* `reports/metrics.json`

\---

## 🛡️ Healthy Leaf Protection \& Confidence Policy

### Healthy Leaf Performance:

* **Total Ground-Truth Healthy Samples**: 502
* **Correctly Identified Healthy**: 498
* **Misclassified as Diseased**: Only 4 out of 502
* **Healthy Precision**: **98.81%**
* **Healthy Recall**: **99.20%**
* **Healthy F1-Score**: **99.01%**
* **Healthy-to-Disease False Alarm Rate**: **0.80%**

### Data-Backed Confidence Threshold:

* Average confidence on correct predictions: **99.67%**
* Average confidence on incorrect predictions: **81.75%**
* **Selected Decision Threshold**: **75.0%**

  * Predictions $\\ge 75%$ are reported with full diagnosis and Grad-CAM map.
  * Predictions $< 75%$ trigger a **Low Confidence** warning advisory.
  * Non-leaf images (blank screens, synthetic noise, screenshots) are intercepted by the vegetative foliage validation layer.

\---

## 📁 Project Directory Structure

```text
apple\\\_disease\\\_detection-main/
│
├── PAT/                            # Dataset directory (train \\\& test splits)
│   ├── train/                      # 7,771 training images across 4 classes
│   └── test/                       # 1,943 untouched evaluation images
│
├── model/                          # Trained model artifacts
│   ├── apple\\\_disease\\\_model.keras   # Native Keras format (primary)
│   ├── apple\\\_disease\\\_model.h5      # Legacy H5 format
│   └── class\\\_names.json            # Authoritative class label mapping
│
├── reports/                        # Evaluation reports \\\& plots
│   ├── classification\\\_report.txt   # Complete classification metrics
│   ├── confusion\\\_matrix.png        # Seaborn confusion matrix heatmap
│   ├── training\\\_history.png        # Accuracy and loss curves
│   ├── dataset\\\_report.txt          # Class counts and audit statistics
│   └── metrics.json                # Structured metrics JSON
│
├── presentation/                   # Project presentation assets
│   ├── project\\\_summary.md          # Executive summary
│   ├── model\\\_results.md            # Detailed performance tables
│   ├── architecture.md             # Neural network diagram and flow
│   └── demo\\\_instructions.md        # Walkthrough instructions
│
├── static/                         # Frontend styling, scripts, and demo assets
│   ├── css/main.css                # Custom CSS styles
│   ├── js/main.js                  # Dynamic UI \\\& multi-language handler
│   ├── languages.json              # UI translation strings (EN, HI, TE)
│   └── uploads/                    # Runtime upload cache \\\& Grad-CAM outputs
│
├── templates/                      # Jinja2 HTML templates
│   ├── base.html                   # Master layout with theme \\\& language toggle
│   └── index.html                  # Main diagnostic upload interface
│
├── app.py                          # Flask backend web application
├── train.py                        # Model training and evaluation script
├── test\\\_model.py                   # Standalone CLI inference tool
├── generate\\\_dataset\\\_report.py      # Dataset auditing script
├── test\\\_app\\\_endpoints.py           # Automated integration test script
├── requirements.txt                # Production dependencies
└── README.md                       # Comprehensive documentation
```

\---

## 💻 Installation \& Setup

### Prerequisites

* Python 3.12 (or 3.10+)
* Windows, Linux, or macOS

### 1\. Clone or Open Workspace

```bash
cd C:\\\\Internship\\\_Project\\\\apple\\\_disease\\\_detection-main
```

### 2\. Create and Activate Virtual Environment

```bash
# Windows
python -m venv venv
venv\\\\Scripts\\\\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3\. Install Required Dependencies

```bash
pip install -r requirements.txt
```

\---

## 🚀 Running the Application

### Start the Flask Server

```bash
python app.py
```

### Open in Browser

Navigate to:
👉 **http://127.0.0.1:5000** (or **http://localhost:5000**)

### Using the Web UI

1. Select your preferred language (**English**, **हिन्दी**, or **తెలుగు**).
2. Choose dark or light mode using the theme icon (`🌙` / `☀️`).
3. Click **Choose Image** and select any apple leaf photo.
4. Click **Predict Disease** to view the diagnosed class, real confidence percentage, Grad-CAM saliency heatmap, and customized remedies.

\---

## 🔍 CLI Inference with test\_model.py

To classify any image directly from the terminal without starting the web server:

```bash
python test\\\_model.py path/to/leaf\\\_image.jpg
```

**Example Output:**

```text
==================================================
APPLE LEAF DISEASE DETECTION - INFERENCE RESULT
==================================================
Image             : PAT/test/healthy/01b32971-5125-4982-98e2-22daa9ae864a\\\_\\\_\\\_RS\\\_HL 7977.JPG
Predicted class   : Healthy Leaf
Raw class         : healthy
Confidence        : 100.00%
Top predictions   : Healthy Leaf: 100.00%, Cedar Apple Rust: 0.00%, Black Rot: 0.00%
Decision          : High Confidence Diagnosis: Healthy Leaf
Preprocessing     : 224x224 RGB, MobileNetV2 preprocess\\\_input \\\[-1, 1]
Model used        : model/apple\\\_disease\\\_model.keras
==================================================
```

\---

## 🔮 Limitations \& Future Scope

### Current Limitations:

* The model is specialized for apple foliage. Non-apple tree leaves (e.g., grape, tomato) will be flagged as low-confidence or rejected by the vegetative check.
* Extreme overexposure or severe motion blur can reduce confidence scores below the 75% threshold.

### Future Scope:

* Integration of object detection (YOLOv8) to locate and bound multiple leaves within whole-canopy photographs.
* On-device edge deployment using TensorFlow Lite (TFLite) for offline smartphone field diagnosis without internet connectivity.
* Voice assistance for regional farmers in Hindi and Telugu.

\---

## 📄 License \& Attribution

* Built for educational, research, and agricultural demonstration purposes.
* Dataset courtesy of the **Plant Pathology / FGVC** challenge and agricultural research repositories.



