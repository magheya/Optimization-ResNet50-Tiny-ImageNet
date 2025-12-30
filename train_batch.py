#!/usr/bin/env python
# coding: utf-8

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, random_split
import torchvision.models as models

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
# NOTE: For profiling speed, 1 epoch is enough. 
# We are measuring "speed", not "accuracy" right now.
BATCH_SIZE = 256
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


# ----------------------------------------------------------------------
# Training Function
# ----------------------------------------------------------------------
def train(model, train_loader, val_loader, epochs, optimizer, criterion, device):
    print(f"Starting training on {device}...")
    
    # We add a timer to measure pure training throughput
    total_start = time.time()

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Helper for printing speed
        epoch_start = time.time()

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Forward
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Optional: Print every 100 steps to see progress
            if i % 100 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Step [{i}/{len(train_loader)}] Loss: {loss.item():.4f}")

        # End of epoch stats
        epoch_duration = time.time() - epoch_start
        train_acc = 100 * correct / total
        
        # Only evaluate if we are not just profiling speed (evaluation takes time too)
        # val_acc = evaluate(model, val_loader, device) 
        val_acc = 0.0 # Skipping val for pure speed profiling

        print(f"Epoch [{epoch+1}/{epochs}] Finished.")
        print(f"Duration: {epoch_duration:.2f}s | Speed: {total/epoch_duration:.1f} img/sec")
        print(f"Train Acc: {train_acc:.2f}%")

    print(f"Total Time: {time.time() - total_start:.2f}s")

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
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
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
    train(model, train_loader, val_loader, EPOCHS, optimizer, criterion, device)


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()
