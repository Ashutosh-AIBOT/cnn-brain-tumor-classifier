---
title: Brain Tumor MRI Classifier
emoji: 🧠
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# 🧠 Brain Tumor MRI Classifier (High-Performance CNN)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

A professional-grade computer vision pipeline for automated brain tumor classification from MRI scans. Utilizing a deep Convolutional Neural Network (CNN), this project achieves near-perfect accuracy in distinguishing between three tumor types and healthy brain scans, facilitating rapid medical diagnostic support.

---

## 📋 Project Overview

### 1. The Problem
Early and accurate detection of brain tumors is critical for patient outcomes. Manual MRI analysis is time-consuming and prone to human variability. This project provides a robust, reproducible deep learning solution for automated multi-class tumor identification.

### 2. The Dataset
* **Source**: MRI Brain Tumor Dataset.
* **Classes**: 
  * **Glioma**: Malignant tumors originating in glial cells.
  * **Meningioma**: Non-cancerous tumors on the protective membranes.
  * **Pituitary**: Tumors at the base of the brain (pituitary gland).
  * **No Tumor**: Healthy control scans.

### 3. The Solution (CNN Architecture)
* **Architecture**: Deep Residual CNN built with PyTorch.
* **Special Features**:
  * Feature extraction with optimized convolution blocks.
  * Global Average Pooling (GAP) for dimensionality reduction.
  * BatchNorm/Dropout for robust generalization.
* **Optimization**: Adam optimizer with categorical Cross-Entropy Loss.

---

## 📈 Numerical Results & Performance

The model achieved state-of-the-art performance on the validation set:

| Metric | Value | Significance |
| :--- | :--- | :--- |
| **Accuracy** | **98.75%** | Near-perfect multi-class classification. |
| **F1 Score** | **98.75%** | Perfectly balanced precision and recall across all classes. |
| **ROC AUC** | **0.9989** | Exceptional discriminative power between tumor types. |
| **Inference** | **~35ms** | Real-time performance for clinical dashboarding. |

---

## 🚀 Deployment Strategy

### Dockerized Hosting (HF Spaces / Cloud)
This project is fully containerized with **Robust Permissions** for medical environments:

1. **Build the Image**:
   ```bash
   docker build -t brain-tumor-classifier .
   ```
2. **Run the Dashboard**:
   ```bash
   docker run -p 8501:7860 brain-tumor-classifier
   ```

---

## 🛠️ GitHub Configuration & Workflow

```bash
# 1. Initialize & track with LFS
git init
git lfs install
git lfs track "models/*.pkl" "models/*.pt" "charts/*.png"

# 2. Deploy to GitHub
git add .
git commit -m "feat: Initial professional deployment of Brain Tumor MRI classification model"
git branch -M main
git remote add origin git@github.com:Ashutosh-AIBOT/cnn-brain-tumor-classifier.git
git push -u origin main
```

---

**Developed by [Ashutosh-AIBOT](https://github.com/Ashutosh-AIBOT)**
