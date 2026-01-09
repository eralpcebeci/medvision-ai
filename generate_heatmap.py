import torch
import cv2
import numpy as np
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
from grad_cam import GradCAM

# MODELİ YÜKLE
model_path = "best_model_20251201_174750.pth"  # dosya adını sende oluşanla değiştir
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
num_ftrs = model.fc.in_features
model.fc = torch.nn.Linear(num_ftrs, 2)
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# DÖNÜŞÜMLER
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# GÖRÜNTÜ SEÇ
IMG_PATH = "data/chest_xray/test/PNEUMONIA/person1_virus_6.jpeg"  # istediğin resmi seçebilirsin
image = Image.open(IMG_PATH).convert('RGB')
input_tensor = transform(image).unsqueeze(0)

# GRAD-CAM
cam = GradCAM(model, target_layer=model.layer4)
heatmap = cam.generate(input_tensor)

# GÖRSELLEŞTİRME
img_np = np.array(image)
heatmap_resized = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
heatmap_colored = cv2.applyColorMap((heatmap_resized*255).astype(np.uint8), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img_np, 0.6, heatmap_colored, 0.4, 0)

plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.imshow(img_np)
plt.title("Orijinal X-Ray")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(overlay)
plt.title("AI Tespiti (Grad-CAM)")
plt.axis("off")

plt.show()
