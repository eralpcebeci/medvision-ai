import os
import shutil
from datetime import datetime

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms, models

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from PIL import Image

# ============ AYARLAR ============

DATA_DIR = "data/chest_xray"
TEST_DIR = os.path.join(DATA_DIR, "test")

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_model_20251201_174750.pth"   # <-- kendi best model dosyan

TEMP = 2.0   # main.py ile aynı temperature


# ============ MODELİ YÜKLE ============

def load_model():
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(CLASS_NAMES))

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model


# ============ TRANSFORM ============

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ============ ANALİZ ============

def analyze():
    model = load_model()

    test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=16, shuffle=False
    )

    all_labels = []
    all_preds = []
    all_probs = []

    # Yanlış sınıflandırılanları kopyalayacağımız klasörler
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out = os.path.join("analysis", f"misclassified_{ts}")
    os.makedirs(base_out, exist_ok=True)

    normal_as_pneu_dir = os.path.join(base_out, "NORMAL_as_PNEUMONIA")
    pneu_as_normal_dir = os.path.join(base_out, "PNEUMONIA_as_NORMAL")
    os.makedirs(normal_as_pneu_dir, exist_ok=True)
    os.makedirs(pneu_as_normal_dir, exist_ok=True)

    # ImageFolder dosya yollarını almak için:
    # test_dataset.samples -> [(path, class_idx), ...]
    file_paths = [s[0] for s in test_dataset.samples]

    idx_counter = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            logits = logits / TEMP
            probs_tensor = F.softmax(logits, dim=1)
            probs_np = probs_tensor.cpu().numpy()

            preds = np.argmax(probs_np, axis=1)

            # Biriktir
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs_np.tolist())

            # Yanlış sınıflananları diske kopyala
            batch_size = images.size(0)
            for i in range(batch_size):
                true_idx = int(labels[i].cpu().item())
                pred_idx = int(preds[i])
                if true_idx != pred_idx:
                    src_path = file_paths[idx_counter]

                    # NORMAL -> PNEUMONIA hatası
                    if CLASS_NAMES[true_idx] == "NORMAL" and CLASS_NAMES[pred_idx] == "PNEUMONIA":
                        dst = os.path.join(
                            normal_as_pneu_dir,
                            os.path.basename(src_path)
                        )
                        shutil.copy(src_path, dst)

                    # PNEUMONIA -> NORMAL hatası
                    if CLASS_NAMES[true_idx] == "PNEUMONIA" and CLASS_NAMES[pred_idx] == "NORMAL":
                        dst = os.path.join(
                            pneu_as_normal_dir,
                            os.path.basename(src_path)
                        )
                        shutil.copy(src_path, dst)

                idx_counter += 1

    # Sonuçlar
    print("=== TEST SONUÇLARI ===")
    print("Confusion Matrix (gerçek satır, tahmin sütun):")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

    print(f"\nYanlış sınıflandırılan görüntüler kaydedildi: {base_out}")
    print("NORMAL olup PNEUMONIA denilenler:", normal_as_pneu_dir)
    print("PNEUMONIA olup NORMAL denilenler:", pneu_as_normal_dir)


if __name__ == "__main__":
    analyze()
