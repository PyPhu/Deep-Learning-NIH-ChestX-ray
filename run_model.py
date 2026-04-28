import torch
from torch import nn
from torchvision.transforms import transforms
from torchvision import models
from torch.optim import Adam
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import os
from glob import glob
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, roc_auc_score, classification_report

class customdata(Dataset):
    def __init__(self, df, image_dir, label_map, transform=None):
        self.df = df
        self.image_dir = image_dir
        self.label_map = label_map
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_name = row['Image Index']
        img_path = self.image_dir.get(image_name)

        image = Image.open(img_path).convert("RGB")
        labels = row['Finding Labels'].split('|')
        target = torch.zeros(len(self.label_map))
        for L in labels:
            if L in self.label_map:
                target[self.label_map[L]] = 1.0
        
        if self.transform:
            image = self.transform(image)
        return image, target

def main():
    df = pd.read_csv('Project-NIH Chest X-rays/3/Data_Entry_2017.csv')
    all_unique_labels = sorted(list(set(l for lbl in df['Finding Labels'] for l in lbl.split('|'))))
    all_labels = [l for l in all_unique_labels if l != 'No Finding']
    label_map = {label: i for i, label in enumerate(all_labels)}
    num_classes = len(label_map)

    image_path = glob("Project-NIH Chest X-rays/3/images*/**/*.png", recursive=True)
    image_dir = {os.path.basename(path): path for path in image_path}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    gss = GroupShuffleSplit(test_size=0.15, random_state=42) # ปรับสัดส่วนตามเหมาะสม
    train_idx, val_idx = next(gss.split(df, groups=df['Patient ID']))
    train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(7),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)), # คงที่ ไม่มีการสุ่ม
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = customdata(train_df, image_dir, label_map, train_transform)
    val_dataset   = customdata(val_df, image_dir, label_map, val_transform)

    # Sampler
    labels_matrix = train_df['Finding Labels'].str.get_dummies(sep='|')
    if 'No Finding' in labels_matrix.columns:
        labels_matrix = labels_matrix.drop(columns=['No Finding'])
    
    class_counts = labels_matrix.values.sum(axis=0)
    class_weights = 1 / (class_counts + 1e-6)
    sample_weights = (labels_matrix.values * class_weights).sum(axis=1)
    sample_weights[sample_weights == 0] = np.mean(class_weights)
    
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler, num_workers=8, pin_memory=(device == "cuda"))
    val_loader   = DataLoader(val_dataset, batch_size=64, num_workers=4, pin_memory=True)

    model = models.densenet121(weights='IMAGENET1K_V1')
    for param in model.parameters(): 
        param.requires_grad = False
    
    num_ftrs = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, num_classes)
    )
    
    #Unfreeze  Denseblock4 and Classifier
    for param in model.features.denseblock4.parameters(): 
        param.requires_grad = True
        
    model = model.to(device)

    optimizer = Adam([
        {'params': model.features.denseblock4.parameters(), 'lr': 1e-4},
        {'params': model.classifier.parameters(), 'lr': 3e-4}
    ])
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    criterion = nn.BCEWithLogitsLoss()
    
    best_f1_macro = 0
    best_model_path = "best_model.pth"
    EPOCH = 15

    for epoch in range(EPOCH):
        # Unfreeze Denseblock 3 in 3rd Epoch 
        if epoch == 3:
            print("\n>>> Unfreezing denseblock3...")
            for param in model.features.denseblock3.parameters():
                param.requires_grad = True
            
            optimizer = Adam([
                {'params': model.features.denseblock3.parameters(), 'lr': 5e-5},
                {'params': model.features.denseblock4.parameters(), 'lr': 1e-4},
                {'params': model.classifier.parameters(), 'lr': 3e-4}
            ], weight_decay=1e-5)
            
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

        model.train()
        total_loss_train = 0
        for batch_idx, (imgs, lbls) in enumerate(train_loader):
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            total_loss_train += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch [{epoch+1}/{EPOCH}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}")

        # Validation
        model.eval()
        all_probs_val, all_targets_val = [], []
        val_loss = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, lbls).item()
                all_probs_val.append(torch.sigmoid(outputs).cpu())
                all_targets_val.append(lbls.cpu())

        all_probs_val = torch.cat(all_probs_val).numpy()
        all_targets_val = torch.cat(all_targets_val).numpy()

        # Find best thresholds
        thresholds = []
        for i in range(num_classes):
            best_t, best_f1_c = 0.5, 0
            for t in np.arange(0.05, 0.7, 0.01):
                pred_c = (all_probs_val[:, i] > t).astype(int)
                f1_c = f1_score(all_targets_val[:, i], pred_c, zero_division=0)
                if f1_c > best_f1_c:
                    best_f1_c, best_t = f1_c, t
            thresholds.append(best_t)

        thresholds = np.array(thresholds)
        pred_val = (all_probs_val > thresholds).astype(int)
        
        f1_macro = f1_score(all_targets_val, pred_val, average='macro', zero_division=0)
        f1_micro = f1_score(all_targets_val, pred_val, average='micro', zero_division=0)
        auc_score = roc_auc_score(all_targets_val, all_probs_val, average='macro')
        
        scheduler.step(f1_macro)
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n--- Epoch {epoch+1}/{EPOCH} | LR: {current_lr:.6f} ---")
        
        if f1_macro > best_f1_macro:
            best_f1_macro = f1_macro
            torch.save({
                'model_state_dict': model.state_dict(), 
                'thresholds': thresholds, 
                'label_map': label_map,
                'all_labels': all_labels
            }, best_model_path)
            print("🔥 Saved best model")

        print(f"Train Loss: {total_loss_train/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        print(f"F1 Macro: {f1_macro:.4f} | F1 Micro: {f1_micro:.4f} | AUC: {auc_score:.4f}")
        print(classification_report(all_targets_val, pred_val, target_names=all_labels, zero_division=0))

if __name__ == "__main__":
    main()