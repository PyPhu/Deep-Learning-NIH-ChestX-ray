import torch
from torch import nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
import os
from PIL import Image
from glob import glob
from sklearn.metrics import classification_report, multilabel_confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import matplotlib.pyplot as plt
import seaborn as sns

from run_model import customdata 

def plot_roc(all_targets, all_probs, all_labels):
    plt.figure()
    for i, label in enumerate(all_labels):
        fpr, tpr, _ = roc_curve(all_targets[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{label} (AUC={roc_auc:.2f})")
    
    plt.plot([0,1], [0,1], linestyle='--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (per class)")
    plt.legend(fontsize=6)
    plt.show()


def plot_pr(all_targets, all_probs, all_labels):
    plt.figure()
    for i, label in enumerate(all_labels):
        precision, recall, _ = precision_recall_curve(all_targets[:, i], all_probs[:, i])
        plt.plot(recall, precision, label=label)
    
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(fontsize=6)
    plt.show()


def plot_distribution(all_probs):
    plt.figure()
    plt.hist(all_probs.flatten(), bins=50)
    plt.title("Prediction Probability Distribution")
    plt.xlabel("Probability")
    plt.ylabel("Frequency")
    plt.show()


def plot_confusion(mcm, all_labels):
    for i, label in enumerate(all_labels):
        plt.figure()
        sns.heatmap(mcm[i], annot=True, fmt="d")
        plt.title(label)
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.show()

# Main
def test_only():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    df = pd.read_csv('Project-NIH Chest X-rays/3/Data_Entry_2017.csv')
    all_unique_labels = sorted(list(set(l for lbl in df['Finding Labels'] for l in lbl.split('|'))))
    all_labels = [l for l in all_unique_labels if l != 'No Finding']
    label_map = {label: i for i, label in enumerate(all_labels)}
    num_classes = len(all_labels)

    # split
    gss_main = GroupShuffleSplit(test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss_main.split(df, groups=df['Patient ID']))
    temp_df = df.iloc[temp_idx]

    gss_val_test = GroupShuffleSplit(test_size=0.50, random_state=42)
    val_idx, test_idx = next(gss_val_test.split(temp_df, groups=temp_df['Patient ID']))
    test_df = temp_df.iloc[test_idx]

    # model
    model = models.densenet121(weights=None)
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, num_classes)
    )

    checkpoint = torch.load("Project-NIH Chest X-rays/best_model.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_thresholds = checkpoint['thresholds']

    model = model.to(device)
    model.eval()

    # data
    image_path = glob("Project-NIH Chest X-rays/3/images*/**/*.png", recursive=True)
    image_dir = {os.path.basename(path): path for path in image_path}

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = customdata(test_df, image_dir, label_map, test_transform)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    # inference
    all_probs, all_targets = [], []
    print(f"🚀 Testing on {len(test_df)} images...")

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            all_probs.append(torch.sigmoid(outputs).cpu())
            all_targets.append(lbls.cpu())

    all_probs = torch.cat(all_probs).numpy()
    all_targets = torch.cat(all_targets).numpy()

    pred_test = (all_probs > best_thresholds).astype(int)

    # Result
    print("\n" + "="*30)
    print("      FINAL TEST RESULT")
    print("="*30)

    print(classification_report(all_targets, pred_test, target_names=all_labels, zero_division=0))

    mcm = multilabel_confusion_matrix(all_targets, pred_test)

    for i, label in enumerate(all_labels):
        tn, fp, fn, tp = mcm[i].ravel()
        recall = tp / (tp + fn + 1e-6)
        precision = tp / (tp + fp + 1e-6)

        print(f"\n[{label:15}] | TP: {tp:4}, TN: {tn:4}, FP: {fp:4}, FN: {fn:4}")
        print(f"                 | Recall: {recall:.4f} | Precision: {precision:.4f}")

    # Plot
    print("\n📊 Plotting graphs...")
    plot_roc(all_targets, all_probs, all_labels)
    plot_pr(all_targets, all_probs, all_labels)
    plot_distribution(all_probs)
    plot_confusion(mcm, all_labels)

if __name__ == "__main__":
    test_only()