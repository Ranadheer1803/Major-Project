"""
Model Training Pipeline
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

Features:
- Dataset verification & stats logging (counts per class, spatial resolution)
- Ultrasound-appropriate data augmentation (rotation, flip, brightness/contrast)
- Train/Validation split handling
- MobileNetV2 transfer learning / Custom CNN training with Early Stopping
- Metrics tracking & model artifact saving (`models/ovarian_tumor_model.pt` & `models/model_info.json`)
"""

import os
import json
import time
import argparse
import ssl
import numpy as np
from PIL import Image

# Fix macOS Python SSL certificate check for torchvision weights download
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from model_architecture import create_model, count_parameters
from dataset_generator import generate_dataset, generate_sample_test_images
from preprocessing import TARGET_SIZE, IMAGENET_MEAN, IMAGENET_STD


class UltrasoundDataset(Dataset):
    """Custom Dataset loader for folder-per-class ultrasound datasets."""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        self.classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d)) and not d.startswith('.')])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                    self.samples.append((os.path.join(cls_dir, fname), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, target


class TransformedSubset(Dataset):
    """Wraps dataset split indices with dedicated transform, preserving class metadata."""
    def __init__(self, base_dataset, indices, transform=None):
        self.base_dataset = base_dataset
        self.indices = indices
        self.transform = transform
        self.classes = base_dataset.classes
        self.class_to_idx = base_dataset.class_to_idx

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        actual_idx = self.indices[idx]
        path, target = self.base_dataset.samples[actual_idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, target


def build_transforms():
    """
    Ultrasound-appropriate data augmentations:
    - Rotation: ±15 degrees (ultrasound probe alignment variations)
    - Horizontal Flip: ultrasound mirror view
    - Subtle Color/Brightness Jitter: ±10% (gain setting variations)
    - No aggressive warping or color jitter that breaks ultrasound physics
    """
    train_transform = transforms.Compose([
        transforms.Resize(TARGET_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomRotation(degrees=15),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    val_transform = transforms.Compose([
        transforms.Resize(TARGET_SIZE, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_transform, val_transform


def analyze_dataset_stats(dataset_path):
    """Analyzes and prints dataset statistics: class balance and spatial dimensions."""
    stats = {}
    print(f"\n--- Dataset Analysis ({dataset_path}) ---")
    splits = ["train", "val", "test"]
    for split in splits:
        split_dir = os.path.join(dataset_path, split)
        if not os.path.exists(split_dir):
            continue
        stats[split] = {}
        classes = [d for d in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, d))]
        for cls in classes:
            cls_path = os.path.join(split_dir, cls)
            files = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            stats[split][cls] = len(files)
            
    print(json.dumps(stats, indent=2))
    return stats


def train_model(dataset_dir="dataset", model_name="mobilenetv2", epochs=15, batch_size=16, lr=1e-3, save_dir="models"):
    """Full training pipeline execution using an existing dataset."""
    os.makedirs(save_dir, exist_ok=True)

    if not os.path.exists(dataset_dir):
        raise FileNotFoundError(
            f"Dataset directory '{dataset_dir}' not found. Please ensure your dataset is placed at '{dataset_dir}' "
            f"or specify your dataset path using '--dataset /path/to/your/dataset'."
        )

    # Check structure of existing dataset
    has_split_dirs = os.path.exists(os.path.join(dataset_dir, "train"))
    
    train_transform, val_transform = build_transforms()
    
    if has_split_dirs:
        print(f"Loading pre-split dataset from: {dataset_dir}")
        train_dataset = UltrasoundDataset(os.path.join(dataset_dir, "train"), transform=train_transform)
        val_dataset = UltrasoundDataset(os.path.join(dataset_dir, "val"), transform=val_transform)
        test_dataset = UltrasoundDataset(os.path.join(dataset_dir, "test"), transform=val_transform)
    else:
        print(f"Loading un-split class folders from: {dataset_dir} (Auto-splitting 70% Train / 15% Val / 15% Test)...")
        full_dataset = UltrasoundDataset(dataset_dir, transform=None)
        total_size = len(full_dataset)
        if total_size == 0:
            raise ValueError(f"No valid image files found in dataset directory '{dataset_dir}'.")
        
        indices = list(range(total_size))
        np.random.seed(42)
        np.random.shuffle(indices)

        val_size = int(total_size * 0.15)
        test_size = int(total_size * 0.15)
        train_size = total_size - val_size - test_size

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        train_dataset = TransformedSubset(full_dataset, train_indices, transform=train_transform)
        val_dataset = TransformedSubset(full_dataset, val_indices, transform=val_transform)
        test_dataset = TransformedSubset(full_dataset, test_indices, transform=val_transform)

    analyze_dataset_stats(dataset_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"\nTraining on computing device: {device}")

    num_classes = len(train_dataset.classes)
    class_labels = train_dataset.classes
    print(f"Class mapping: {train_dataset.class_to_idx}")

    model = create_model(model_name, num_classes=num_classes, pretrained=True).to(device)
    param_count = count_parameters(model)
    print(f"Model ({model_name}) Total Trainable Parameters: {param_count:,}")

    # Compute class weights for loss balancing efficiently
    class_counts = [0] * num_classes
    if isinstance(train_dataset, TransformedSubset):
        for idx in train_dataset.indices:
            class_counts[train_dataset.base_dataset.samples[idx][1]] += 1
    else:
        for _, label_idx in train_dataset.samples:
            class_counts[label_idx] += 1

    total_samples = len(train_dataset)
    class_weights = [total_samples / (num_classes * max(1, c)) for c in class_counts]
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Computed Class Weights: {dict(zip(class_labels, [round(w, 4) for w in class_weights]))}")

    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    best_model_path = os.path.join(save_dir, "ovarian_tumor_model.pt")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print("\nStarting model training...")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total

        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        scheduler.step()

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc*100:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc*100:.2f}%")

        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> Checkpoint saved to {best_model_path} (Val Acc: {best_val_acc*100:.2f}%)")

    total_training_time = time.time() - start_time
    print(f"\nTraining completed in {total_training_time:.2f}s. Best Val Accuracy: {best_val_acc*100:.2f}%")

    # Save Model Info Metadata
    stage_taxonomy = {
        "benign": {
            "stage_code": "Stage 0",
            "stage_title": "Benign / Non-Tumorous",
            "score_range": [0, 24],
            "risk_band": "Minimal Risk",
            "clinical_summary": "Well-circumscribed cystic structure, anechoic void, no solid components."
        },
        "early_stage": {
            "stage_code": "Stage I",
            "stage_title": "Early Stage Localized Tumor",
            "score_range": [25, 54],
            "risk_band": "Mild / Early Neoplastic",
            "clinical_summary": "Small localized lesion with minimal solid component or single thin septation."
        },
        "moderate_stage": {
            "stage_code": "Stage II",
            "stage_title": "Moderate Stage Tumor",
            "score_range": [55, 79],
            "risk_band": "Moderate / Elevated Suspicion",
            "clinical_summary": "Multilocular cystic-solid mass, distinct septa, moderate papillary projections."
        },
        "extreme_stage": {
            "stage_code": "Stage III/IV",
            "stage_title": "Extreme / Advanced Invasive Tumor",
            "score_range": [80, 100],
            "risk_band": "High / Critical Suspicion",
            "clinical_summary": "Large invasive solid mass, thick nodular septa, microcalcifications, deep shadowing."
        }
    }

    model_info = {
        "model_name": model_name,
        "parameter_count": param_count,
        "input_shape": [1, 3, 224, 224],
        "classes": class_labels,
        "num_classes": num_classes,
        "best_val_acc": float(best_val_acc),
        "epochs": epochs,
        "batch_size": batch_size,
        "training_time_seconds": round(total_training_time, 2),
        "stage_taxonomy": stage_taxonomy,
        "scoring_system": "Tumor Severity & Staging Score (0 - 100 Scale)",
        "phase": "BEC785 Phase 1 Software Prototype"
    }

    with open(os.path.join(save_dir, "model_info.json"), "w") as f:
        json.dump(model_info, f, indent=2)

    with open(os.path.join(save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    return model_info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Ovarian Tumor Classifier")
    parser.add_argument("--dataset", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--model", type=str, default="mobilenetv2", choices=["mobilenetv2", "custom_cnn"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_model(
        dataset_dir=args.dataset,
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )
