# 🚀 Demo Instructions & Presentation Walkthrough

## How to Run the Application

### 1. Environment Setup
```bash
# Ensure Python 3.12+ environment
cd C:\Internship_Project\apple_disease_detection-main

# Install dependencies
pip install -r requirements.txt
```

### 2. Start the Web Server
```bash
python app.py
```
Open your browser to:
👉 **http://localhost:5000** (or **http://127.0.0.1:5000**)

---

## Live Demonstration Flow

### Step 1: Homepage Introduction
- Point out the clean UI, dark mode toggle, and language selector (**English**, **हिन्दी**, **తెలుగు**).
- Explain the four supported conditions: Apple Scab, Black Rot, Cedar Apple Rust, and Healthy.

### Step 2: Healthy Leaf Upload
- Upload a healthy apple leaf from `PAT/test/healthy/` or `static/uploads/apple_leafff.jpg`.
- **Result**: Confidently identifies **Healthy Leaf** without false alarms.
- Highlights that pesticides are not needed and provides preventative maintenance advice.

### Step 3: Diseased Leaf Diagnosis & Grad-CAM
- Upload a diseased leaf (e.g., from `PAT/test/cedar_apple_rust/` or `PAT/test/apple_scab/`).
- Show the **Grad-CAM Heatmap**: Saliency map accurately highlights the disease spots on the leaf surface.
- Review the tailored agricultural remedies: Precautions, Organic/Chemical Fertilizers, and Fungicide/Pesticide spray recommendations.

### Step 4: Multi-Language Demonstration
- Change the language dropdown to **हिन्दी** or **తెలుగు** and observe instant localization of all diagnosis text, remedies, and class names.

### Step 5: CLI Demonstration
Run direct command-line diagnosis:
```bash
python test_model.py static/uploads/apple_leafff.jpg
```
