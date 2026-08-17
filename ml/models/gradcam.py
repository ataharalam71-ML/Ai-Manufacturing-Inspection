"""
gradcam.py
----------
Grad-CAM (Gradient-weighted Class Activation Mapping) explainability for the
defect classifier -- see docs/ROADMAP.md item 9. Instead of just reporting a
confidence number, this produces a heatmap over the input image showing
*which pixels* pushed the model toward its prediction, which is what turns
"my model has 95% accuracy" into "here's why it made this call."

Implemented from scratch against the ResNet/EfficientNet backbones in
classifier.py (no extra dependency beyond torch) via forward/backward hooks
on the last convolutional feature map.

Usage:
    from ml.models.gradcam import GradCAM
    cam = GradCAM(model, target_layer=model.layer4[-1])   # resnet
    heatmap, predicted_class = cam(image_tensor)           # HxW in [0,1]
"""
from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class GradCAM:
    def __init__(self, model, target_layer):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch is required for Grad-CAM.")
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        # Keep the handles so callers can release the hooks. A GradCAM built
        # per-request without this would stack a new pair of hooks on the same
        # layer every time, slowing every subsequent forward pass -- so
        # ml/inference.py builds one instance and reuses it.
        self._handles = [
            self.target_layer.register_forward_hook(forward_hook),
            self.target_layer.register_full_backward_hook(backward_hook),
        ]

    def remove(self):
        """Detach the hooks from the model."""
        for handle in getattr(self, "_handles", []):
            handle.remove()
        self._handles = []

    def __call__(self, input_tensor, class_idx: int | None = None):
        """input_tensor: (1, C, H, W). Returns (heatmap [H,W] in [0,1], class_idx)."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        score = output[0, class_idx]
        score.backward(retain_graph=True)

        # Global-average-pool the gradients -> per-channel importance weights
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, float(torch.softmax(output, dim=1)[0, class_idx].item())


def overlay_heatmap(image_bgr: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45):
    """Blend a [0,1] heatmap onto a BGR uint8 image using a JET colormap.
    Returns a BGR uint8 image, same size as `image_bgr`."""
    import cv2
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.resize(heatmap_color, (image_bgr.shape[1], image_bgr.shape[0]))
    return cv2.addWeighted(heatmap_color, alpha, image_bgr, 1 - alpha, 0)


def overlay_mask_and_heatmap(image_bgr: np.ndarray, heatmap: np.ndarray,
                              mask: np.ndarray, heat_alpha: float = 0.25,
                              fill_alpha: float = 0.45):
    """The operator-facing explainability image.

    Two things matter to someone judging a part, and they are not the same:
    where the model *looked* (the heatmap) and which pixels were actually
    *measured* (the mask that severity and every measurement derive from).
    Showing only the heatmap -- the textbook Grad-CAM picture -- gives a soft
    blob that reads as "the defect is somewhere in here", which is exactly the
    complaint it deserves.

    So the heatmap goes underneath at low opacity as context, and the measured
    mask is drawn on top: tinted fill plus a crisp contour, so the reported
    area percentage is literally the region outlined.
    """
    import cv2
    out = overlay_heatmap(image_bgr, heatmap, alpha=heat_alpha)

    binary = (mask > 0).astype(np.uint8)
    if binary.sum():
        fill = out.copy()
        fill[binary > 0] = (0, 0, 255)            # BGR red
        out = cv2.addWeighted(fill, fill_alpha, out, 1 - fill_alpha, 0)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = 1 if max(image_bgr.shape[:2]) < 400 else 2
        cv2.drawContours(out, contours, -1, (60, 220, 255), thickness, cv2.LINE_AA)
    return out


def default_target_layer(model, backbone: str):
    """Pick the layer Grad-CAM hooks, per backbone.

    Textbook Grad-CAM hooks the *last* conv layer, but for defect localization
    that is too coarse to be useful: on a 200px input, a ResNet's layer4 emits a
    7x7 grid, so every CAM cell covers a 28x28 pixel block and the upsampled map
    can only ever be a blob. A thin scratch or a hairline inclusion gets reported
    as a rounded rectangle covering a third of the part.

    layer3 emits 13x13 (about 15x15 px per cell) -- roughly 4x the spatial
    detail, while still deep enough to stay class-discriminative, since the
    gradients are taken with respect to the predicted class either way.
    Verified side by side on NEU test images: layer3 tracks the actual defect
    geometry where layer4 draws an ellipse around it. layer2 (25x25) was also
    tried and is too shallow -- it fires on texture everywhere and loses the
    defect.
    """
    if backbone.startswith("resnet"):
        return model.layer3[-1]
    if backbone.startswith("efficientnet"):
        # features[-1] is the 1280-channel head conv (7x7); step back to the
        # last inverted-residual stage for the same reason as above.
        return model.features[-3]
    raise ValueError(f"No default target layer known for backbone: {backbone}")
