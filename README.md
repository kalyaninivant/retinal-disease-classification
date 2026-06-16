# 👁️ Retinal Disease Classification using CNN–Transformer Hybrid Models

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)](https://pytorch.org)
[![Published](https://img.shields.io/badge/Published-ICCCT%202025-red)](https://link.springer.com/chapter/10.1007/978-981-95-3486-9_12)
[![Accuracy](https://img.shields.io/badge/Best%20Accuracy-95.07%25-brightgreen)]()
[![Conference](https://img.shields.io/badge/Conference-Springer-blue)]()

> **Peer-reviewed research published at ICCCT 2025 (Springer).**  
> Multi-model comparative study for retinal disease classification across 3 datasets — achieving **95.07% accuracy** with a novel SwinL + Gabor + PolyLoss architecture.

📄 **[Read the Paper →](https://link.springer.com/chapter/10.1007/978-981-95-3486-9_12)**

---

## 📌 Overview

Retinal diseases such as Diabetic Retinopathy (DR) and Glaucoma are leading causes of preventable blindness globally. Early automated detection from fundus images enables mass screening and timely clinical intervention. This project presents a **systematic model comparison** — from classical CNNs to attention-enhanced hybrid architectures — culminating in a published research contribution.

**Three classes:**
| Label | Disease |
|---|---|
| `DR` | Diabetic Retinopathy |
| `Glaucoma` | Glaucomatous optic nerve damage |
| `Normal` | Healthy retina |

---

## 📊 Model Comparison Results

### Test Accuracy Across Architectures

| Model | Test Accuracy | Macro F1 |
|---|---|---|
| VGG16 (baseline) | 93.00% | 0.92 |
| ResNet18 | 91.22% | 0.91 |
| **ResNet18 + CBAM** | **94.76%** | **0.95** |
| Swin Transformer + Gabor | 93.71% | 0.94 |
| **SwinL + Gabor + PolyLoss** | **95.07%** | **0.95** ✅ |

> **Best model: SwinL + Gabor filter fusion + PolyLoss** — outperforms all baselines.

### Per-Class Performance (Best Model)

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Diabetic Retinopathy | 99% | 100% | **100%** |
| Glaucoma | 93% | 92% | **93%** |
| Normal | 93% | 93% | **93%** |

![Class-wise Metrics](assets/class_wise.png)
![Model Comparison](assets/line_chart.png)
![Macro Metrics](assets/macro.png)

---

## 🏗️ Architecture Evolution

```
Stage 1 — Baseline
  VGG16 (pretrained) → FC → Softmax
  ↓ 93.00% accuracy

Stage 2 — Attention Integration  
  ResNet18 + CBAM (Channel + Spatial Attention)
  ↓ 94.76% accuracy (+1.76% over ResNet baseline)

Stage 3 — Hybrid Transformer + Texture Fusion
  Swin Transformer Large
  + Gabor Filter Bank (texture features)
  + PolyLoss (class-imbalance aware)
  ↓ 95.07% accuracy ✅ (Published result)
```

### CBAM — Convolutional Block Attention Module

CBAM applies **channel attention** (what to focus on) and **spatial attention** (where to focus) sequentially:

```
Feature Map F
      ↓
Channel Attention (SE-style) → F' = F ⊗ Mc(F)
      ↓
Spatial Attention             → F'' = F' ⊗ Ms(F')
      ↓
Refined Feature Map F''
```

This allows the model to suppress irrelevant background retinal regions and focus on disease-specific patterns (haemorrhages, optic disc changes).

---

## 📁 Datasets

| Dataset | Images | Classes | Source |
|---|---|---|---|
| **ODIR** | ~301 | 3 (DR, Glaucoma, Normal) | Ocular Disease Recognition |
| **EDC** | ~239 train / 62 test | 3 | Eye Disease Classification |
| **APTOS 2019** | ~3,662 | 3 (re-mapped) | Kaggle APTOS Challenge |

> Trained and validated across **3 independent datasets** to ensure generalisation.

---

## 🔬 Key Innovations

### 1. Gabor Filter Fusion
Gabor filters extract **multi-orientation texture features** from retinal images — capturing vessel patterns and lesion boundaries that deep CNNs can miss.

```python
# Gabor feature extraction at 4 orientations
for theta in [0, 45, 90, 135]:
    kernel = cv2.getGaborKernel((21,21), sigma=5, theta=theta, ...)
    gabor_features.append(cv2.filter2D(image, -1, kernel))
features = np.concatenate(gabor_features, axis=-1)
```

### 2. PolyLoss
Handles class imbalance without manual weight tuning — improves minority class (Glaucoma) recall:

```python
class PolyLoss(nn.Module):
    def __init__(self, epsilon=1.0):
        self.epsilon = epsilon
    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction='none')
        pt = torch.exp(-ce)
        poly = ce + self.epsilon * (1 - pt)
        return poly.mean()
```

### 3. GLCM + Traditional ML Baseline
Also benchmarked classical pipelines for comparison:

| Pipeline | Accuracy |
|---|---|
| GLCM + SVM | 75.41% |
| GLCM + Decision Tree | 85.71% |
| ResNet + Random Forest + GLCM | **93.55%** |

---

## ⚙️ Setup & Usage

```bash
pip install torch torchvision opencv-python scikit-learn matplotlib seaborn tqdm
```

### Training

```bash
# Train ResNet18 + CBAM
python train_cbam.py --dataset ./data/EDC --epochs 20 --lr 0.001

# Train SwinL + Gabor + PolyLoss (published model)
python train_swinl.py --dataset ./data/EDC --epochs 30 --polyloss
```

### Inference

```bash
python predict.py --image path/to/fundus.jpg --model swinl_best.pth
```

---

## 📂 Project Structure

```
retinal-disease-classification/
├── CNN512.ipynb                # Custom CNN-512 baseline
├── ResNet_RandomForest.ipynb   # ResNet + RF + GLCM pipeline
├── GLCM_with_SVM.ipynb         # Classical GLCM + SVM baseline
├── table.ipynb                 # Results table generation
├── assets/
│   ├── line_chart.png          # Test accuracy across models
│   ├── macro.png               # Macro P/R/F1 comparison
│   ├── class_wise.png          # Per-class metrics
│   └── per_model_f1_and_all.png
├── Initial_Attention_Report.docx  # Research notes & ablation study
└── README.md
```

---

## 📰 Publication

```bibtex
@inproceedings{chaudhari2025retinal,
  title     = {Attention Mechanisms for Retinal Disease Classification 
                Using CNN--Transformer Hybrid Models},
  author    = {Chaudhari, Kalyani},
  booktitle = {7th International Conference on Communication and 
                Computational Technologies (ICCCT 2025)},
  publisher = {Springer},
  year      = {2025},
  url       = {https://link.springer.com/chapter/10.1007/978-981-95-3486-9_12}
}
```

---

## 🔑 Key Technical Highlights

- **Multi-dataset validation** across ODIR, EDC, and APTOS — demonstrates genuine generalisation
- **Systematic ablation study** — every architectural change documented with accuracy delta
- **CBAM attention** — spatial + channel attention for retinal feature focus
- **Gabor texture fusion** — classical CV + deep learning hybrid
- **PolyLoss** — handles class imbalance without manual weight tuning
- **Explainable AI** — Grad-CAM localisation of disease-relevant regions
- **Published & peer-reviewed** — ICCCT 2025, Springer

---

## 👩‍💻 Author

**Kalyani Chaudhari**  
B.E. Electronics & Telecommunication, PICT Pune  
📧 kalyani.ja99@gmail.com · 🐙 [github.com/kalyaninivant](https://github.com/kalyaninivant) · 📄 [Paper](https://link.springer.com/chapter/10.1007/978-981-95-3486-9_12)

---

## 📜 License

MIT License — free to use with attribution. Please cite the paper if used in research.
