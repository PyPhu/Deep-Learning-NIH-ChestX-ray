# NIH Chest X-ray Multi-Label Classification

## Overview

This project implements a deep learning model for **multi-label classification** of chest X-ray images using the [NIH ChestX-ray14 dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data). The model can predict multiple thoracic diseases from a single chest X-ray image.

### Key Features
- **Multi-label classification**: Detects 14 different thoracic diseases simultaneously
- **Transfer learning**: Uses DenseNet121 pre-trained on ImageNet
- **Progressive unfreezing**: Gradually unfreezes layers for fine-tuning
- **Class imbalance handling**: Uses WeightedRandomSampler
- **Optimized thresholds**: Per-class threshold optimization for better F1 scores

---

## Dataset

The NIH ChestX-ray14 dataset contains 112,120 frontal-view X-ray images from 30,805 unique patients with disease labels extracted from associated radiological reports.

### Disease Classes (14 labels)
| Class | Description |
|-------|-------------|
| Atelectasis | Lung collapse |
| Cardiomegaly | Enlarged heart |
| Effusion | Fluid accumulation in pleural space |
| Infiltration | Lung tissue abnormality |
| Mass | Lung mass/nodule |
| Nodule | Small lung nodule |
| Pneumonia | Lung infection |
| Pneumothorax | Air in pleural space |
| Consolidation | Lung tissue consolidation |
| Pleural Thickening | Pleural membrane thickening |
| Emphysema | Lung air sac damage |
| Fibrosis | Lung scarring |
| Edema | Lung fluid accumulation |
| Hernia | Diaphragmatic hernia |

---

## Model Architecture

### Base Model
- **Architecture**: DenseNet121 (pretrained on ImageNet1K_V1)
- **Feature extractor**: All convolutional layers frozen initially
- **Classifier**: Custom head with Dropout(0.5) + Linear(1024, num_classes)

### Training Strategy

#### Phase 1: Feature Extraction
```python
# Freeze all pretrained layers
for param in model.parameters(): 
    param.requires_grad = False

# Unfreeze only DenseBlock4 and Classifier
for param in model.features.denseblock4.parameters(): 
    param.requires_grad = True
```

#### Phase 2: Progressive Unfreezing (Epoch 3)
```python
# Unfreeze DenseBlock3 for deeper feature learning
for param in model.features.denseblock3.parameters():
    param.requires_grad = True
```

### Data Augmentation

**Training transforms:**
- Resize to 256×256
- RandomResizedCrop(224, scale=(0.8, 1.0))
- RandomHorizontalFlip
- RandomRotation(±7°)
- Normalize: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]

**Validation transforms:**
- Resize to 224×224 (fixed)
- Normalize (same as training)

### Training Configuration
| Parameter | Value |
|-----------|-------|
| Batch size | 64 |
| Epochs | 15 |
| Optimizer | Adam |
| Learning rate (classifier) | 3e-4 |
| Learning rate (denseblock4) | 1e-4 |
| Learning rate (denseblock3) | 5e-5 |
| Weight decay | 1e-5 |
| Loss function | BCEWithLogitsLoss |
| Scheduler | ReduceLROnPlateau (mode=max, factor=0.5, patience=2) |

### Class Imbalance Handling
```python
# Calculate class weights inversely proportional to frequency
class_weights = 1 / (class_counts + 1e-6)

# Apply WeightedRandomSampler during training
sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
```

---

## Scripts

### 1. run_model.py — Training Script

Trains the multi-label classification model with the following flow:

```bash
python Project-NIH\ Chest\ X-rays\run_model.py
```

**Key functions:**

| Function | Description |
|----------|-------------|
| `customdata(Dataset)` | Custom PyTorch Dataset for loading images and multi-label targets |
| `main()` | Main training loop with validation and model checkpointing |

**Output:**
- `best_model.pth`: Saved model checkpoint containing:
  - `model_state_dict`: Model weights
  - `thresholds`: Optimized per-class thresholds
  - `label_map`: Label-to-index mapping
  - `all_labels`: List of class names

**Training process:**
1. Load and preprocess dataset (85% train / 15% validation split using GroupShuffleSplit)
2. Apply data augmentation
3. Train with BCE loss
4. Validate and compute F1/AUC scores
5. Optimize per-class thresholds for best F1
6. Save best model based on macro F1 score

---

### 2. test_best_model.py — Testing Script

Evaluates the trained model on held-out test data:

```bash
python Project-NIH\ Chest\ X-rays\test_best_model.py
```

**Key functions:**

| Function | Description |
|----------|-------------|
| `plot_roc()` | Plots ROC curve for each class with AUC values |
| `plot_pr()` | Plots Precision-Recall curve for each class |
| `plot_distribution()` | Shows histogram of prediction probabilities |
| `plot_confusion()` | Plots confusion matrix for each class (multi-label) |
| `test_only()` | Main testing pipeline |

**Data split:**
- 70% training → 15% validation → 15% test (using GroupShuffleSplit)

**Evaluation metrics:**
- Classification Report (Precision, Recall, F1-score per class)
- Per-class confusion matrix (TP, TN, FP, FN)
- ROC curves with AUC scores
- Precision-Recall curves
- Prediction probability distribution

---

## Model Performance

The following images show the test results:

### Classification Report
![Classification Report](images/Screenshot%20(24).png)

### Per-Class Performance Metrics
![Per-Class Metrics](images/Screenshot%20(23).png)

### ROC Curves
![ROC Curves](images/Screenshot%20(6).png)

### Precision-Recall Curves
![PR Curves](images/Screenshot%20(7).png)

### Prediction Probability Distribution
![Probability Distribution](images/Screenshot%20(8).png)

### Confusion Matrices
![Confusion Matrix of Atelectasis](images/Screenshot%20(9).png)
![Confusion Matrix of Cardiomegaly](images/Screenshot%20(10).png)
![Confusion Matrix of Consolidation](images/Screenshot%20(11).png)
![Confusion Matrix of Edema](images/Screenshot%20(12).png)
![Confusion Matrix of Effusion](images/Screenshot%20(13).png)
![Confusion Matrix of Emphysema](images/Screenshot%20(14).png)
![Confusion Matrix of Fibrosis](images/Screenshot%20(15).png)
![Confusion Matrix of Hernia](images/Screenshot%20(16).png)
![Confusion Matrix of Infiltration](images/Screenshot%20(17).png)
![Confusion Matrix of Mass](images/Screenshot%20(18).png)
![Confusion Matrix of Nodule](images/Screenshot%20(19).png)
![Confusion Matrix of Pleural_Thickening](images/Screenshot%20(20).png)
![Confusion Matrix of Pneumonia](images/Screenshot%20(21).png)
![Confusion Matrix of Pnneumothorax](images/Screenshot%20(22).png)

---

## Usage

### Training
```bash
# Navigate to project directory
cd "Project-NIH Chest X-rays"

# Run training
python run_model.py
```

### Testing
```bash
# Ensure best_model.pth exists in project directory
python test_best_model.py
```

### Requirements
```
torch
torchvision
pandas
numpy
scikit-learn
Pillow
matplotlib
seaborn
```

