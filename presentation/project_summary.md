# 🍎 Apple Leaf Disease Detection - Project Summary

## Executive Overview
The **Apple Leaf Disease Detection System** is an end-to-end Computer Vision & Deep Learning web application designed to help farmers, agriculturalists, and researchers accurately identify and diagnose foliar conditions in apple crops.

### Key Objectives
1. **Accurate Disease Classification**: Distinguish between four primary leaf conditions:
   - **Apple Scab** (*Venturia inaequalis*)
   - **Black Rot** (*Botryosphaeria obtusa*)
   - **Cedar Apple Rust** (*Gymnosporangium juniperi-virginianae*)
   - **Healthy Leaf**
2. **Healthy Class Protection**: Eliminate false-disease diagnoses for healthy leaves.
3. **Multi-Language Accessibility**: Provide actionable precautions, fertilizers, and pesticide treatments in **English**, **Hindi**, and **Telugu**.
4. **Transparent AI & Visual Explanations**: Incorporate **Grad-CAM** saliency heatmaps to show users the exact leaf regions driving model predictions.
5. **Data-Driven Confidence & Uncertainty**: Flag ambiguous, blurry, or non-leaf uploads as low-confidence instead of making false claims.

---

## Technical Highlights
- **Model Backbone**: MobileNetV2 with ImageNet pretrained transfer learning.
- **Dataset**: Plant Pathology dataset (9,714 images total, 100% verified integrity).
- **Backend**: Flask REST API with secure file handling and lazy model caching.
- **Explainability**: Integrated Grad-CAM class activation mapping.
- **UI/UX**: Responsive Bootstrap 5 theme with dark/light mode toggle and animated result indicators.
