import os
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

# ======================
# 1) AYARLAR
# ======================
DATA_DIR = "data/chest_xray"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")
TEST_DIR  = os.path.join(DATA_DIR, "test")

BATCH_SIZE = 16
NUM_EPOCHS = 5           # istersen sonra 10-15'e çıkarırız
LR = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Kullanılan cihaz:", DEVICE)


# ======================
# 2) TRANSFORMS (ÖN İŞLEME)
# ======================
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ======================
# 3) DATASET & DATALOADER
# ======================
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset   = datasets.ImageFolder(VAL_DIR,   transform=val_test_transform)
test_dataset  = datasets.ImageFolder(TEST_DIR,  transform=val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

class_names = train_dataset.classes
print("Sınıflar:", class_names)   # ['NORMAL', 'PNEUMONIA'] olmalı


# ======================
# 4) SINIF AĞIRLIKLARI (CLASS WEIGHTS)
# ======================
# Dengesizliği azaltmak için, daha az olan sınıfa daha yüksek ağırlık veriyoruz.
normal_dir = os.path.join(TRAIN_DIR, "NORMAL")
pneu_dir   = os.path.join(TRAIN_DIR, "PNEUMONIA")

normal_count = len(os.listdir(normal_dir))
pneu_count   = len(os.listdir(pneu_dir))

print(f"TRAIN NORMAL: {normal_count}")
print(f"TRAIN PNEUMONIA: {pneu_count}")

# ImageFolder sınıf sırası alfabetik: ['NORMAL', 'PNEUMONIA']
# Dolayısıyla weight[0] -> NORMAL, weight[1] -> PNEUMONIA
# NORMAL daha az olduğu için ona daha büyük ağırlık veriyoruz.
ratio = pneu_count / normal_count if normal_count > 0 else 1.0
class_weights = torch.tensor([ratio, 1.0], dtype=torch.float32).to(DEVICE)

print("Sınıf ağırlıkları (NORMAL, PNEUMONIA):", class_weights.tolist())


# ======================
# 5) MODEL: RESNET18 PRETRAINED
# ======================
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(class_names))  # 2 sınıf

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# ======================
# 6) EĞİTİM VE DEĞERLENDİRME FONKSİYONLARI
# ======================
def train_one_epoch(epoch):
    model.train()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]", ncols=100)
    for images, labels in loop:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        preds = torch.argmax(outputs, dim=1)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

        loop.set_postfix(loss=loss.item())

    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_acc


def evaluate(loader, mode="Val"):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        loop = tqdm(loader, desc=f"[{mode}]", ncols=100)
        for images, labels in loop:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.cpu().numpy().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(all_labels, all_preds)

    print(f"\n{mode} Loss: {epoch_loss:.4f} | {mode} Acc: {epoch_acc:.4f}")
    if mode != "Train":
        print(f"{mode} Classification Report:")
        print(classification_report(all_labels, all_preds, target_names=class_names))

    return epoch_loss, epoch_acc


# ======================
# 7) EĞİTİM DÖNGÜSÜ
# ======================
best_val_acc = 0.0
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_path = f"best_model_{timestamp}.pth"

for epoch in range(NUM_EPOCHS):
    train_loss, train_acc = train_one_epoch(epoch)
    val_loss, val_acc = evaluate(val_loader, mode="Val")

    print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
    print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")

    # En iyi modeli kaydet
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), model_path)
        print(f"✅ Yeni en iyi model kaydedildi: {model_path} (Val Acc: {best_val_acc:.4f})")

print("\nEğitim tamamlandı.")
print("En iyi doğrulama doğruluğu:", best_val_acc)

# ======================
# 8) TEST SETİNDE DEĞERLENDİRME
# ======================
print("\n--- TEST SET SONUÇLARI ---")
_ = evaluate(test_loader, mode="Test")
