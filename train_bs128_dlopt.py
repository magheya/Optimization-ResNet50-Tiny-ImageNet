#!/usr/bin/env python
# coding: utf-8

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, random_split
import torchvision.models as models

import json
import platform
from datetime import datetime
from time import perf_counter

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
# NOTE: For profiling speed, 1 epoch is enough. 
# We are measuring "speed", not "accuracy" right now.
BATCH_SIZE = 128
EPOCHS = 1        
LEARNING_RATE = 0.001

# Update this path to where you extracted the zip file
# If you are local, it might be just "./tiny-imagenet-200/train"
BASE_PATH = './tiny-imagenet-200'

DATASET_PATH = os.path.join(BASE_PATH, 'train')

# ----------------------------------------------------------------------
# Evaluation Function
# ----------------------------------------------------------------------
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return 100 * correct / total

def make_run_dir():
    os.makedirs("logs", exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("logs", run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def log_batch_times(csv_path, rows):
    # rows: list of dicts
    import csv
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

# ----------------------------------------------------------------------
# Training Function
# ----------------------------------------------------------------------
def train(model, train_loader, val_loader, epochs, optimizer, criterion, device, run_dir):
    print(f"Starting training on {device}...")
    total_start = perf_counter()

    all_rows = []  # per-batch log rows

    for epoch in range(epochs):
        model.train()
        correct, total = 0, 0

        epoch_start = perf_counter()
        t_data = 0.0
        t_compute = 0.0

        end = perf_counter()  # marks end of previous step (or epoch start)

        for i, (images, labels) in enumerate(train_loader):
            # time spent waiting for the batch from DataLoader
            now = perf_counter()
            data_time = now - end
            t_data += data_time

            images = images.to(device)   # baseline: keep as-is for step 1
            labels = labels.to(device)

            comp_start = perf_counter()

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            comp_time = perf_counter() - comp_start
            t_compute += comp_time

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # record one row per batch
            all_rows.append({
                "epoch": epoch + 1,
                "batch": i,
                "batch_size": labels.size(0),
                "data_time_s": data_time,
                "compute_time_s": comp_time,
                "loss": float(loss.item()),
            })

            end = perf_counter()

        epoch_duration = perf_counter() - epoch_start
        train_acc = 100 * correct / total
        img_per_sec = total / epoch_duration

        print(f"Epoch [{epoch+1}/{epochs}] Finished.")
        print(f"Duration: {epoch_duration:.2f}s | Speed: {img_per_sec:.1f} img/sec")
        print(f"Train Acc: {train_acc:.2f}%")
        print(f"Data time: {t_data:.2f}s | Compute time: {t_compute:.2f}s")

        # save per-epoch summary
        summary = {
            "epoch": epoch + 1,
            "total_images": total,
            "epoch_duration_s": epoch_duration,
            "img_per_sec": img_per_sec,
            "train_acc": train_acc,
            "data_time_s": t_data,
            "compute_time_s": t_compute,
        }
        write_json(os.path.join(run_dir, f"epoch_{epoch+1}_summary.json"), summary)

    # save batch CSV + run-level summary
    if all_rows:
        log_batch_times(os.path.join(run_dir, "batch_times.csv"), all_rows)

    total_time = perf_counter() - total_start
    write_json(os.path.join(run_dir, "run_summary.json"), {"total_time_s": total_time})
    print(f"Total Time: {total_time:.2f}s")

# ----------------------------------------------------------------------
# Main Script
# ----------------------------------------------------------------------
def main():
    # 0. Check Device
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    run_dir = make_run_dir()

    print(f"Run dir: {run_dir}")

    env_info = {
        "timestamp": datetime.now().isoformat(),
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "dataset_path": DATASET_PATH,
    }
    write_json(os.path.join(run_dir, "env.json"), env_info)

    # 1. Setup Data Transforms (CPU Bound)
    transform = transforms.Compose([
        transforms.RandomResizedCrop(64),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 2. Check path
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset not found at {DATASET_PATH}. Please unzip 'tiny-imagenet-200.zip' here.")
        return

    # 3. Create Dataset (The Bottleneck: ImageFolder)
    print("Loading dataset from disk (this causes I/O latency)...")
    full_dataset = datasets.ImageFolder(root=DATASET_PATH, transform=transform)

    # Split: 70% train, 20% val, 10% test
    # Note: For optimization proof, we only really care about the Train Loader speed
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.2 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    print(f"Dataset Split -> Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # 4. Create DataLoaders
    # Bottleneck alert: num_workers=2 is low, and reading small files is slow.
    
    # 4. Create DataLoaders (DataLoader tuning)
    nw = min(8, os.cpu_count() or 2)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=nw,
        persistent_workers=True,
        prefetch_factor=4
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=nw,
        persistent_workers=True,
        prefetch_factor=4
    )
    
    # 5. Setup Model
    print("Initializing ResNet50...")
    model = models.resnet50(weights=None)
    
    # Modify last layer for 200 classes
    model.fc = nn.Linear(model.fc.in_features, 200)
    model.to(device)

    # 6. Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 7. Run Training
    train(model, train_loader, val_loader, EPOCHS, optimizer, criterion, device, run_dir)

# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()
