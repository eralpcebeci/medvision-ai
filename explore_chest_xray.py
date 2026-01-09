import os
import random
import cv2
import matplotlib.pyplot as plt

# ======================
# 1) KLASÖR YAPISI
# ======================
DATA_DIR = "data/chest_xray"  # gerekirse burayı değiştir
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR   = os.path.join(DATA_DIR, "val")
TEST_DIR  = os.path.join(DATA_DIR, "test")

CLASSES = ["NORMAL", "PNEUMONIA"]

print("Veri Klasörleri:")
print("TRAIN ->", TRAIN_DIR)
print("VAL   ->", VAL_DIR)
print("TEST  ->", TEST_DIR)

# ======================
# 2) GÖRÜNTÜ SAYILARINI KONTROL
# ======================
print("\n--- GÖRÜNTÜ SAYILARI (TRAIN) ---")
for c in CLASSES:
    class_dir = os.path.join(TRAIN_DIR, c)
    if not os.path.exists(class_dir):
        print(f"UYARI: {class_dir} bulunamadı!")
        continue
    count = len(os.listdir(class_dir))
    print(f"TRAIN {c}: {count} görüntü")

print("\n--- GÖRÜNTÜ SAYILARI (VAL) ---")
for c in CLASSES:
    class_dir = os.path.join(VAL_DIR, c)
    if not os.path.exists(class_dir):
        print(f"UYARI: {class_dir} bulunamadı!")
        continue
    count = len(os.listdir(class_dir))
    print(f"VAL {c}: {count} görüntü")

print("\n--- GÖRÜNTÜ SAYILARI (TEST) ---")
for c in CLASSES:
    class_dir = os.path.join(TEST_DIR, c)
    if not os.path.exists(class_dir):
        print(f"UYARI: {class_dir} bulunamadı!")
        continue
    count = len(os.listdir(class_dir))
    print(f"TEST {c}: {count} görüntü")


# ======================
# 3) ÖRNEK GÖRÜNTÜLERİ GÖSTER
# ======================
def show_examples(label, n=4):
    class_dir = os.path.join(TRAIN_DIR, label)
    images = os.listdir(class_dir)
    if len(images) == 0:
        print(f"{label} klasöründe görüntü yok!")
        return

    images = random.sample(images, min(n, len(images)))

    plt.figure(figsize=(12, 4))
    for i, img_name in enumerate(images):
        img_path = os.path.join(class_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Görüntü okunamadı: {img_path}")
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(1, len(images), i+1)
        plt.imshow(img)
        plt.title(label)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("\nNORMAL örnekleri gösteriliyor...")
    show_examples("NORMAL", n=4)

    print("\nPNEUMONIA örnekleri gösteriliyor...")
    show_examples("PNEUMONIA", n=4)
