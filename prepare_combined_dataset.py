import os
import shutil
from pathlib import Path

# KAYNAK DATASETLER
# Mevcut Mooney dataset'in kökü
MOONEY_ROOT = Path("data/chest_xray")  # train/val/test altında NORMAL + PNEUMONIA var

# Pediatric dataset'in kökü (sende B yapısı var: train/ ve test/ direkt burada)
PEDIATRIC_ROOT = Path("data/pediatric_pneumonia_chest_xray")

# HEDEF BİRLEŞİK DATASET
COMBINED_ROOT = Path("data/medvision_combined")

CLASS_DIRS = ["NORMAL", "PNEUMONIA_BACTERIA", "PNEUMONIA_VIRUS"]


def ensure_dirs():
    for split in ["train", "val", "test"]:
        for cls in CLASS_DIRS:
            dst = COMBINED_ROOT / split / cls
            dst.mkdir(parents=True, exist_ok=True)


def copy_mooney():
    print(">>> Mooney dataset'i kopyalanıyor...")
    for split in ["train", "val", "test"]:
        src_split = MOONEY_ROOT / split
        if not src_split.exists():
            print(f"[Mooney] {src_split} bulunamadı, atlanıyor.")
            continue

        # NORMAL
        normal_src = src_split / "NORMAL"
        if normal_src.exists():
            for fname in os.listdir(normal_src):
                src_path = normal_src / fname
                dst_path = COMBINED_ROOT / split / "NORMAL" / fname
                shutil.copy2(src_path, dst_path)

        # PNEUMONIA → BACTERIA/VIRUS
        pneu_src = src_split / "PNEUMONIA"
        if pneu_src.exists():
            for fname in os.listdir(pneu_src):
                lower = fname.lower()
                if "bacteria" in lower:
                    cls = "PNEUMONIA_BACTERIA"
                elif "virus" in lower or "viral" in lower:
                    cls = "PNEUMONIA_VIRUS"
                else:
                    print(f"[Mooney][UYARI] Bakteri/virus ayrımı yapılamadı: {fname}")
                    continue

                src_path = pneu_src / fname
                # dosya kaynağını görmek için prefix ekliyoruz
                dst_path = COMBINED_ROOT / split / cls / f"mooney_{fname}"
                shutil.copy2(src_path, dst_path)


def copy_pediatric():
    print(">>> Pediatric dataset'i kopyalanıyor...")

    # SENDEKİ YAPI:
    # data/pediatric_pneumonia_chest_xray/
    #   train/NORMAL, train/PNEUMONIA
    #   test/NORMAL,  test/PNEUMONIA

    chest_root = PEDIATRIC_ROOT  # direkt buradan başlıyoruz

    if not chest_root.exists():
        print(f"[Pediatric] {chest_root} bulunamadı, klasör yolunu kontrol et.")
        return

    # Pediatric'te 'train' ve 'test' var
    mapping = {
        "train": "train",
        "test": "test",  # istersek 'val' yapıp başka kombinasyonlar da deneyebiliriz
    }

    for ped_split, combined_split in mapping.items():
        src_split = chest_root / ped_split
        if not src_split.exists():
            print(f"[Pediatric] {src_split} yok, atlanıyor.")
            continue

        # NORMAL klasörü
        normal_src = src_split / "NORMAL"
        if normal_src.exists():
            for fname in os.listdir(normal_src):
                src_path = normal_src / fname
                dst_path = COMBINED_ROOT / combined_split / "NORMAL" / f"ped_{fname}"
                shutil.copy2(src_path, dst_path)

        # PNEUMONIA klasörü → bacterial / viral ayrımı yine dosya adından
        pneu_src = src_split / "PNEUMONIA"
        if pneu_src.exists():
            for fname in os.listdir(pneu_src):
                lower = fname.lower()
                if "bacteria" in lower:
                    cls = "PNEUMONIA_BACTERIA"
                elif "virus" in lower or "viral" in lower:
                    cls = "PNEUMONIA_VIRUS"
                else:
                    # Eğer ayrım yoksa, şimdilik atlıyoruz.
                    print(f"[Pediatric][UYARI] Bakteri/virus ayrımı yapılamadı: {fname}")
                    continue

                src_path = pneu_src / fname
                dst_path = COMBINED_ROOT / combined_split / cls / f"ped_{fname}"
                shutil.copy2(src_path, dst_path)


def main():
    ensure_dirs()
    copy_mooney()
    copy_pediatric()
    print(">>> Birleşik dataset hazır:", COMBINED_ROOT.resolve())


if __name__ == "__main__":
    main()
