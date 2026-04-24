# 🫁 CheXpert Pathology Classifier

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

**Multi-label deep learning classifier for detecting chest X-ray pathologies using the Stanford CheXpert dataset, with uncertainty-aware training and Grad-CAM explainability.**

This project implements a ResNet18-based model to simultaneously detect four critical chest conditions from frontal X-ray images. The model handles the inherent uncertainty in radiological labels using the U-Ignore strategy, and provides visual explanations through Grad-CAM heatmaps overlaid on the original images.

---

## 🎯 Target Pathologies

| Condition | Clinical Significance |
|-----------|----------------------|
| **Pleural Effusion** | Fluid accumulation around the lungs |
| **Edema** | Fluid in the lung tissue (pulmonary edema) |
| **Atelectasis** | Partial or complete lung collapse |
| **Cardiomegaly** | Enlarged heart silhouette |

## ✨ Key Features

- **Multi-Label Classification** — Simultaneously predicts 4 pathologies per image
- **Uncertainty-Aware Training** — Implements the U-Ignore approach: uncertain labels (−1.0) are masked during loss computation, preventing noisy gradients
- **Transfer Learning** — Fine-tunes ImageNet-pretrained ResNet18 for medical imaging
- **Grad-CAM Explainability** — Generates class-specific heatmaps showing which image regions influenced the model's predictions
- **Interactive EDA** — Comprehensive exploratory data analysis using Plotly with label distribution plots, co-occurrence matrices, and demographic breakdowns
- **Full Dataset Training** — Final model trained on the complete CheXpert dataset using Apple Silicon (M-series) GPU acceleration

## 🔬 Methodology

### Label Handling Strategy (U-Ignore)

CheXpert labels use a ternary encoding that reflects real-world diagnostic uncertainty:

| Label Value | Meaning | Training Strategy |
|-------------|---------|-------------------|
| `1.0` | Positive | Include in loss |
| `0.0` | Negative | Include in loss |
| `-1.0` | Uncertain | **Exclude from loss** |
| `NaN` | Unmentioned | Treat as negative |

### Architecture

```
Input Image (224×224×3)
        │
        ▼
┌──────────────────┐
│  ResNet18        │  ← ImageNet pretrained weights
│  (Feature        │
│   Extractor)     │
└────────┬─────────┘
         │ 512-dim feature vector
         ▼
┌──────────────────┐
│  Linear(512, 4)  │  ← Custom classification head
│  + Sigmoid       │
└────────┬─────────┘
         │
         ▼
  [P_effusion, P_edema, P_atelectasis, P_cardiomegaly]
```

### Grad-CAM Visualization

The model generates class-activation heatmaps by hooking into the final convolutional layer of ResNet18, enabling clinicians to verify that the model focuses on anatomically relevant regions.

## 📁 Project Structure

```
chexpert-pathology-classifier/
├── notebooks/
│   ├── Chexpert_Master_Analysis.ipynb              # Development notebook (subset training)
│   └── Chexpert_Master_Analysis_mac_version.ipynb  # Full dataset training (Apple Silicon)
├── data/
│   └── README.md                  # CheXpert dataset download instructions
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## 🛠️ Technologies

- **PyTorch** — Deep learning framework
- **torchvision** — ResNet18 architecture and image transforms
- **Plotly** — Interactive EDA visualizations
- **scikit-learn** — Evaluation metrics (AUC-ROC, classification reports)
- **Matplotlib** — Grad-CAM heatmap overlays
- **Pillow** — Image preprocessing
- **NumPy / Pandas** — Data manipulation

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.10
- CUDA-capable GPU (recommended) or Apple Silicon Mac with MPS
- CheXpert dataset ([download instructions](data/README.md))

### Installation

```bash
pip install -r requirements.txt
```

### Running the Notebook

```bash
jupyter notebook notebooks/Chexpert_Master_Analysis_mac_version.ipynb
```

The notebook is self-contained and includes:
1. **EDA** — Label distributions, co-occurrence analysis, sample images
2. **Data Loading** — Custom PyTorch `Dataset` with uncertainty-aware label mapping
3. **Model Training** — ResNet18 fine-tuning with BCE loss (masked for uncertain labels)
4. **Evaluation** — Per-class AUC-ROC, precision/recall, confusion matrices
5. **Grad-CAM** — Visual explanations for model predictions

### Notebooks

| Notebook | Description |
|----------|-------------|
| `Chexpert_Master_Analysis.ipynb` | Development version — subset training for iteration |
| `Chexpert_Master_Analysis_mac_version.ipynb` | **Final version** — full dataset training on Apple Silicon |

## 📥 Dataset

The Stanford CheXpert dataset contains **224,316 chest radiographs** from **65,240 patients**. See [`data/README.md`](data/README.md) for download instructions.

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Abdullah Alghamdi** — [@aalgha7](https://github.com/aalgha7)

## 🔗 References

- Irvin, J. et al. (2019). [CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison](https://arxiv.org/abs/1901.07031). *AAAI 2019*.
- Selvaraju, R. R. et al. (2017). [Grad-CAM: Visual Explanations from Deep Networks](https://arxiv.org/abs/1610.02391). *ICCV 2017*.
