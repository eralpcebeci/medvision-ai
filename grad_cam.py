import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:
    """
    Grad-CAM / Grad-CAM++ implementasyonu.
    Varsayılan: mode="gradcam++"
    clip_low: 0-1 arası, düşük aktivasyonları kesmek için (örn 0.4)
    """

    def __init__(self, model, target_layer, mode: str = "gradcam++", clip_low: float = 0.4):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer
        self.mode = mode.lower()
        self.clip_low = clip_low

        self.activations = None
        self.gradients = None

        # forward hook
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        # backward hook
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def _gradcam(self):
        """
        Klasik Grad-CAM
        """
        # activations: (B, C, H, W)
        # gradients:   (B, C, H, W)
        grads = self.gradients
        acts = self.activations

        # sadece ilk örnek (batch=1) için
        grads = grads[0]      # (C, H, W)
        acts = acts[0]        # (C, H, W)

        # global average pooling gradient
        weights = torch.mean(grads, dim=(1, 2))  # (C,)

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.cpu().numpy()

    def _gradcam_plus(self):
        """
        Grad-CAM++

        Daha net, küçük lezyonlara odaklı bir ısı haritası.
        """
        grads = self.gradients
        acts = self.activations

        grads = grads[0]  # (C, H, W)
        acts = acts[0]    # (C, H, W)

        # ReLU(grad)
        relu_grads = F.relu(grads)

        grad2 = grads ** 2
        grad3 = grads ** 3

        # Her feature map için alpha_kij
        # alpha_kij = grad^2 / (2*grad^2 + A * grad^3 + eps)
        eps = 1e-8
        denom = 2 * grad2 + acts * grad3 + eps
        alpha = grad2 / denom  # (C, H, W)

        # Her kanal için ağırlık: sum_ij(alpha_kij * ReLU(grad_ij))
        weights = torch.sum(alpha * relu_grads, dim=(1, 2))  # (C,)

        cam = torch.zeros(acts.shape[1:], dtype=torch.float32, device=acts.device)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy()

    def generate(self, input_tensor: torch.Tensor, target_class: int):
        """
        input_tensor: (1, C, H, W)
        target_class: int
        """
        self.model.zero_grad()

        # Forward
        logits = self.model(input_tensor)
        score = logits[:, target_class]

        # Backward
        score.backward(retain_graph=True)

        # Grad-CAM / Grad-CAM++ seçimi
        if self.mode == "gradcam++":
            cam = self._gradcam_plus()
        else:
            cam = self._gradcam()

        # Düşük değerleri kırp (daha dar alan)
        if self.clip_low is not None:
            cam[cam < self.clip_low] = 0.0

        # Güvenlik: tekrar 0-1 aralığına normalizasyon
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam
