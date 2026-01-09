import io
import base64
from typing import List

import torch
import torch.nn.functional as F
from torchvision import models, transforms

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image
import numpy as np
import cv2

from grad_cam import GradCAM


# ======================
# 1) AYARLAR
# ======================

MODEL_PATH = "best_model_3class_20251202_015115.pth"  # gerekirse dosya adını kontrol et

CLASS_NAMES = ["NORMAL", "PNEUMONIA_BACTERIA", "PNEUMONIA_VIRUS"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEMP = 2.0

PNEU_STRONG_MIN   = 0.80
NORMAL_STRONG_MIN = 0.70
PNEU_VERY_LOW_MAX = 0.30

# NORMAL için heatmap baskılama eşiği
NORMAL_HEATMAP_OFF_MAX = 0.25  # toplam pnömoni olasılığı bunun altındaysa NORMAL'de hiç heatmap yok


# ======================
# 2) MODELİ YÜKLE
# ======================

def load_model():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(CLASS_NAMES))

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model


model = load_model()

# Grad-CAM++ kullanıyoruz, düşük aktivasyonları kesmek için clip_low=0.4
grad_cam = GradCAM(model, target_layer=model.layer4, mode="gradcam++", clip_low=0.4)


# ======================
# 3) GÖRÜNTÜ TRANSFORM
# ======================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ======================
# 4) FASTAPI
# ======================

app = FastAPI(title="MedVision AI - Chest X-Ray API (3-Class, Grad-CAM++)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "MedVision AI X-Ray API (3-Class, Grad-CAM++) aktif 🔥"}


# ======================
# 5) /predict ENDPOINT
# ======================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # --- 1) Görüntüyü oku ---
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # --- 2) Tensor ---
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # --- 3) Tahmin ---
    with torch.no_grad():
        logits = model(input_tensor)
        logits = logits / TEMP
        probs_tensor = F.softmax(logits, dim=1)[0]
        probs = probs_tensor.cpu().numpy()

    normal_idx = CLASS_NAMES.index("NORMAL")
    bact_idx   = CLASS_NAMES.index("PNEUMONIA_BACTERIA")
    vir_idx    = CLASS_NAMES.index("PNEUMONIA_VIRUS")

    normal_prob = float(probs[normal_idx])
    bact_prob   = float(probs[bact_idx])
    vir_prob    = float(probs[vir_idx])

    pneu_max = max(bact_prob, vir_prob)
    pneu_sum = bact_prob + vir_prob

    # --- 4) KARAR MANTIĞI ---

    top_label = "INCONCLUSIVE"
    top_prob = float(pneu_max if pneu_max > normal_prob else normal_prob)
    top_idx = int(np.argmax(probs))

    # 1) Güçlü pnömoni sinyali
    if pneu_max >= PNEU_STRONG_MIN:
        if bact_prob >= vir_prob:
            top_label = "PNEUMONIA_BACTERIA"
            top_prob  = bact_prob
            top_idx   = bact_idx
        else:
            top_label = "PNEUMONIA_VIRUS"
            top_prob  = vir_prob
            top_idx   = vir_idx

    # 2) Güçlü normal, pnömoni çok düşük
    elif (normal_prob >= NORMAL_STRONG_MIN) and (pneu_sum <= PNEU_VERY_LOW_MAX):
        top_label = "NORMAL"
        top_prob  = normal_prob
        top_idx   = normal_idx

    # 3) Gri bölge
    else:
        if pneu_sum >= normal_prob:
            top_label = "UNCERTAIN_PNEUMONIA_TILT"
            top_prob  = pneu_max
            top_idx   = bact_idx if bact_prob >= vir_prob else vir_idx
        else:
            top_label = "UNCERTAIN_NORMAL_TILT"
            top_prob  = normal_prob
            top_idx   = normal_idx

    # --- 5) Heatmap üretim stratejisi ---

    suppress_heatmap = False

    if (top_label == "NORMAL") and (pneu_sum < NORMAL_HEATMAP_OFF_MAX):
        suppress_heatmap = True

    if (top_label == "UNCERTAIN_NORMAL_TILT") and (pneu_sum < NORMAL_HEATMAP_OFF_MAX):
        suppress_heatmap = True

    if suppress_heatmap:
        cam_map = np.zeros((224, 224), dtype=np.float32)
    else:
        cam_map = grad_cam.generate(input_tensor, target_class=top_idx)

    # --- 6) Görsel overlay ---

    img_np = np.array(image)

    heatmap_resized = cv2.resize(cam_map, (img_np.shape[1], img_np.shape[0]))
    heatmap_uint8 = (heatmap_resized * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_np, 0.8, heatmap_colored, 0.4, 0)

    _, buffer = cv2.imencode(".png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    heatmap_base64 = base64.b64encode(buffer).decode("utf-8")
    heatmap_data_url = f"data:image/png;base64,{heatmap_base64}"

    # --- 7) JSON response ---

    predictions: List[dict] = []
    for i, p in enumerate(probs):
        predictions.append({
            "label": CLASS_NAMES[i],
            "probability": float(p)
        })

    result = {
        "top_prediction": {
            "label": top_label,
            "probability": float(top_prob),
        },
        "probabilities": {
            "NORMAL": normal_prob,
            "PNEUMONIA_BACTERIA": bact_prob,
            "PNEUMONIA_VIRUS": vir_prob,
            "PNEUMONIA_ANY": pneu_sum,
        },
        "predictions": predictions,
        "heatmap": heatmap_data_url,
    }

    return JSONResponse(content=result)


# ======================
# 6) REPLIT RUN BLOĞU
# ======================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000)
