import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
import lmdb
import pickle
import six
from PIL import Image
from torch.utils.data import random_split
from lmdb_dataset import LMDBDataset

# Config
BATCH_SIZE = 512
EPOCHS = 1
LEARNING_RATE = 0.001
LMDB_PATH = './tiny_imagenet_train.lmdb'

# --- Training Loop (Same as Baseline) ---
def train(model, train_loader, epochs, optimizer, criterion, device):
    print(f"Starting LMDB training on {device}...")
    total_start = time.time()

    for epoch in range(epochs):
        model.train()
        total = 0
        epoch_start = time.time()

        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total += labels.size(0)
            if i % 100 == 0: print(f"Step {i}")

        duration = time.time() - epoch_start
        print(f"Epoch Finished. Duration: {duration:.2f}s | Speed: {total/duration:.1f} img/sec")

    print(f"Total Time: {time.time() - total_start:.2f}s")

def main():
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Same transforms as baseline (still on CPU for this test)
    transform = transforms.Compose([
        transforms.RandomResizedCrop(64),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 1. Load the Full LMDB (100k images)
    full_dataset = LMDBDataset(LMDB_PATH, transform=transform)
    
    # 2. Split it exactly like the baseline (70/20/10)
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.2 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    print(f"Dataset Split -> Train: {len(train_dataset)} (Same as Baseline)")

    # 3. Create Loader only for Train (since we are profiling training speed)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 200)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train(model, train_loader, EPOCHS, optimizer, criterion, device)

if __name__ == "__main__":
    main()