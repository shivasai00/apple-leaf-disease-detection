# 🧠 Model Architecture & Deep Learning Pipeline

## 1. Pipeline Overview

```
Input Image (Raw RGB)
         │
         ▼
Bilinear Resize (224 × 224 × 3)
         │
         ▼
MobileNetV2 Normalization (Scaling to [-1, 1])
         │
         ▼
Pretrained MobileNetV2 Backbone (ImageNet feature extraction)
         │
         ▼
Global Average Pooling 2D (1280 features)
         │
         ▼
Batch Normalization & Dropout (p = 0.35)
         │
         ▼
Dense Layer (256 units, ReLU, L2 regularization)
         │
         ▼
Batch Normalization & Dropout (p = 0.20)
         │
         ▼
Dense Layer (128 units, ReLU, L2 regularization)
         │
         ▼
Softmax Output Layer (4 Class Probabilities)
```

## 2. Training Strategy

### Stage 1: Feature Extraction
- **Backbone**: Frozen MobileNetV2 weights.
- **Head**: Dense classifier trained on pre-extracted feature vectors using Adam optimizer ($lr = 10^{-3}$) and categorical cross-entropy.
- **Class Balancing**: Balanced class weighting applied to loss gradients.

### Stage 2: Fine-Tuning
- **Unfreezing**: Top 15 layers of MobileNetV2 unfrozen.
- **Optimization**: Fine-tuned end-to-end with low learning rate ($lr = 10^{-5}$) to adapt high-level convolutional filters to apple leaf spot patterns.

## 3. Grad-CAM (Gradient-Weighted Class Activation Mapping)
- Hooks into the last convolutional feature map (`out_relu` or `Conv_1`).
- Computes gradients of the target class score with respect to convolutional feature activations.
- Produces a smooth jet colormap heatmap overlaid on the original image, indicating the exact necrotic lesions, rust pustules, or scab spots influencing the prediction.
