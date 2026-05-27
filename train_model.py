import os
import sys
import time
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# ============================
# CAU HINH
# ============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'oxford-flowers-102')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VALID_DIR = os.path.join(DATA_DIR, 'valid')
CAT_TO_NAME_FILE = os.path.join(DATA_DIR, 'cat_to_name.json')

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
RANDOM_SEED = 42
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'oxford102_resnet50.pth')
RESULTS_DIR = os.path.join(BASE_DIR, 'results_oxford102')
os.makedirs(RESULTS_DIR, exist_ok=True)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 60)
print("  PHAN LOAI HOA - OXFORD 102 (ResNet50)")
print("=" * 60)

# ============================
# 1. DATA AUGMENTATION & LOADING
# ============================
print("[1/5] Chuan bi du lieu...")

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(30),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VALID_DIR, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

NUM_CLASSES = len(train_dataset.classes)

with open(CAT_TO_NAME_FILE, 'r') as f:
    cat_to_name = json.load(f)

print(f"  So lop (classes):  {NUM_CLASSES}")
print(f"  So anh training:   {len(train_dataset)}")
print(f"  So anh validation: {len(val_dataset)}")

# ============================
# 2. XAY DUNG MO HINH
# ============================
print("\n[2/5] Xay dung mo hinh ResNet50...")
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, NUM_CLASSES)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-7)

# ============================
# 3. TRAINING
# ============================
print("\n[3/5] Bat dau huan luyen...")
best_val_acc = 0.0
patience_counter = 0
patience = 7
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
start_time = time.time()

for epoch in range(EPOCHS):
    epoch_start = time.time()
    
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        correct += outputs.max(1)[1].eq(labels).sum().item()
        total += labels.size(0)
    train_loss = running_loss / total
    train_acc = correct / total

    model.eval()
    val_running_loss, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            val_running_loss += loss.item() * inputs.size(0)
            val_correct += outputs.max(1)[1].eq(labels).sum().item()
            val_total += labels.size(0)
    val_loss = val_running_loss / val_total
    val_acc = val_correct / val_total

    scheduler.step(val_loss)
    current_lr = optimizer.param_groups[0]['lr']
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    history['lr'].append(current_lr)

    epoch_time = time.time() - epoch_start
    print(f"Epoch [{epoch+1:2d}/{EPOCHS}] Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | LR: {current_lr:.1e} | Time: {epoch_time:.1f}s" + (" *BEST*" if val_acc > best_val_acc else ""))

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'state_dict': model.state_dict(), 
            'class_to_idx': train_dataset.class_to_idx
        }, MODEL_SAVE_PATH)
        patience_counter = 0
    else:
        patience_counter += 1

    if patience_counter >= patience:
        print(f"\nEarly Stopping sau {patience} epochs.")
        break

total_time = time.time() - start_time
print(f"Huan luyen hoan tat! Thoi gian: {total_time/60:.1f} phut")

# ============================
# 4. DANH GIA & BIEU DO
# ============================
print("\n[4/5] Ve bieu do...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(history['train_acc'], label='Train')
axes[0].plot(history['val_acc'], label='Validation')
axes[0].set_title('Accuracy')
axes[0].legend()
axes[1].plot(history['train_loss'], label='Train')
axes[1].plot(history['val_loss'], label='Validation')
axes[1].set_title('Loss')
axes[1].legend()
plt.savefig(os.path.join(RESULTS_DIR, 'training_history.png'))

results = {
    'model_name': 'ResNet50_Oxford102',
    'best_val_accuracy': float(best_val_acc),
    'training_time_minutes': round(total_time / 60, 1)
}
with open(os.path.join(RESULTS_DIR, 'results.json'), 'w') as f:
    json.dump(results, f)

print(f"\n[5/5] Hoan tat! Model luu tai: {MODEL_SAVE_PATH}")
