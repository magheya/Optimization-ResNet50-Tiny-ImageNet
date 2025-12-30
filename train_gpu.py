import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import DataLoader, Dataset
import kornia.augmentation as K
import lmdb
import pickle
import six
import numpy as np
from PIL import Image
from torch.utils.data import random_split

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
# Optimization: Increased Batch Size (32 -> 128) because AMP saves VRAM
BATCH_SIZE = 128      
EPOCHS = 1
LEARNING_RATE = 0.001
LMDB_PATH = './tiny_imagenet_train.lmdb'

# ----------------------------------------------------------------------
# 1. OPTIMIZED DATASET (The "Lazy" Loader)
# ----------------------------------------------------------------------
class LMDBDataset(Dataset):
    def __init__(self, lmdb_path):
        self.lmdb_path = lmdb_path
        self.env = None
        self.txn = None
        
        # Read length from DB
        temp_env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        with temp_env.begin(write=False) as txn:
            self.length = int(txn.get('length'.encode('utf-8')).decode('utf-8'))
        temp_env.close()

    def _init_db(self):
        # Open DB inside the worker process (Thread-safe)
        self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        self.txn = self.env.begin(write=False)

    def __getitem__(self, index):
        if self.env is None: self._init_db()
        
        # Fast Read (Zero-Copy)
        raw_bytes = self.txn.get(str(index).encode('utf-8'))
        img_bytes, label = pickle.loads(raw_bytes)
        
        # Optimization: Just decode to Numpy. NO Transforms here!
        # We want the CPU to do as little work as possible.
        img = Image.open(six.BytesIO(img_bytes)).convert('RGB')
        img = np.array(img).transpose(2, 0, 1) # HWC -> CHW
        img = torch.from_numpy(img).float() / 255.0 # Normalize 0-1
        
        return img, label

    def __len__(self):
        return self.length

# ----------------------------------------------------------------------
# 2. GPU AUGMENTATION PIPELINE (The "CPU Offloader")
# ----------------------------------------------------------------------
class GPUAugment(nn.Module):
    def __init__(self):
        super().__init__()
        # Kornia transforms run on GPU (CUDA/MPS)
        # This replaces the CPU 'transforms.Compose'
        self.aug = nn.Sequential(
            K.RandomResizedCrop(size=(64, 64), scale=(0.8, 1.0)),
            K.RandomHorizontalFlip(p=0.5),
            K.Normalize(mean=torch.tensor([0.485, 0.456, 0.406]), 
                        std=torch.tensor([0.229, 0.224, 0.225]))
        )
    
    @torch.no_grad()
    def forward(self, x):
        return self.aug(x)

# ----------------------------------------------------------------------
# Training Loop
# ----------------------------------------------------------------------
def train(model, loader, epochs, optimizer, criterion, device):
    print(f"Starting GPU-Augmented training on {device}...")
    
    # Initialize GPU Transforms
    gpu_transform = GPUAugment().to(device)
    
    # Optimization: Mixed Precision (AMP) Scaler
    # Use torch.amp.GradScaler for better compatibility (CUDA/MPS)
    use_amp = torch.cuda.is_available() or torch.backends.mps.is_available()
    device_type = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # GradScaler is only needed for float16 (CUDA/MPS). CPU uses bfloat16 or float32 which don't need scaling.
    scaler = torch.amp.GradScaler(device_type if device_type != 'cpu' else 'cuda', enabled=use_amp)
    
    total_start = time.time()

    for epoch in range(epochs):
        model.train()
        total = 0
        epoch_start = time.time()

        for i, (images, labels) in enumerate(loader):
            # 1. Move Raw Images to GPU (Fast transfer due to pin_memory)
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            # 2. Augment on GPU (Massive Parallel Speedup)
            images = gpu_transform(images)

            optimizer.zero_grad()

            # 3. Automatic Mixed Precision (Faster Math, Less Memory)
            with torch.amp.autocast(device_type=device_type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total += labels.size(0)
            if i % 50 == 0: 
                print(f"Step {i}/{len(loader)}")

        duration = time.time() - epoch_start
        print(f"Epoch Finished. Duration: {duration:.2f}s | Speed: {total/duration:.1f} img/sec")

    print(f"Total Time: {time.time() - total_start:.2f}s")

# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    # Detect Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.backends.mps.is_available(): 
        device = torch.device('mps')
        
    print(f"Using device: {device}")

    # 1. Load the Full LMDB (100,000 images)
    full_dataset = LMDBDataset(LMDB_PATH)
    
    # 2. Split exactly like the Baseline (70% Train, 20% Val, 10% Test)
    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.2 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )
    
    print(f"Dataset Split -> Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # 3. Create Loader for Training
    # Optimization: num_workers=4, pin_memory=True, persistent_workers=True
    train_loader = DataLoader(train_dataset, 
                              batch_size=BATCH_SIZE, 
                              shuffle=True, 
                              num_workers=4, 
                              pin_memory=True, 
                              persistent_workers=True)

    # (Optional) Create Val/Test loaders if you ever want to run evaluation
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 200)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # We still only run the 'train' loop because we are profiling training throughput
    train(model, train_loader, EPOCHS, optimizer, criterion, device)

if __name__ == "__main__":
    main()
