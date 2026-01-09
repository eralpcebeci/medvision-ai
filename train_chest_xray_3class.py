import os
import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime
from pathlib import Path
import torch.nn as nn
from sklearn.metrics import classification_report
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split

#############################
# CONFIG
#############################

DATA_ROOT = "data/medvision_combined"
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 10
NUM_CLASSES = 3

CLASS_NAMES = ["NORMAL", "PNEUMONIA_BACTERIA", "PNEUMONIA_VIRUS"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Kullanılan cihaz:", DEVICE)

#############################
# TRANSFORMS
#############################

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=7),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

#############################
# LOAD FULL TRAIN DATASET (THEN SPLIT)
#############################

full_train_ds = datasets.ImageFolder(os.path.join(DATA_ROOT, "train"), transform=train_transform)

total_len = len(full_train_ds)
val_len = int(total_len * 0.10)
train_len = total_len - val_len

train_ds, val_ds = random_split(full_train_ds, [train_len, val_len])

test_ds = datasets.ImageFolder(os.path.join(DATA_ROOT, "test"), transform=test_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

print("Toplam Train:", train_len)
print("Toplam Val:", val_len)
print("Toplam Test:", len(test_ds))

#############################
# MODEL (ResNet50)
#############################

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
in_features = model.fc.in_features
model.fc = nn.Linear(in_features, NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# 🔧 verbose parametresini kaldırdık (sende yok)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=2, factor=0.5
)

#############################
# TRAIN LOOP
#############################

best_acc = 0
save_path = f"best_model_3class_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pth"

for epoch in range(1, EPOCHS+1):
    print(f"\nEpoch {epoch}/{EPOCHS}")

    #################### TRAIN ####################
    model.train()
    total_loss, total_correct = 0, 0

    for images, labels in tqdm(train_loader, desc="Train"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(1) == labels).sum().item()

    train_loss = total_loss / train_len
    train_acc = total_correct / train_len

    #################### VALIDATION ####################
    model.eval()
    val_loss, val_correct = 0, 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Val"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()

    val_loss /= val_len
    val_acc = val_correct / val_len

    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f}")

    scheduler.step(val_loss)

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), save_path)
        print(f"✅ En iyi model kaydedildi: {save_path} (Val Acc: {val_acc:.4f})")

#############################
# TEST EVALUATION
#############################

print("\n--- TEST SET EVALUATION ---")
model.load_state_dict(torch.load(save_path))
model.eval()

all_preds, all_labels = [], []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Test"):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)

        preds = outputs.argmax(1).cpu().numpy()
        labs  = labels.cpu().numpy()

        all_preds.extend(preds)
        all_labels.extend(labs)

print("\nClassification Report (TEST):")
print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

print("\nEğitim tamamlandı. En iyi doğrulama doğruluğu:", best_acc)
