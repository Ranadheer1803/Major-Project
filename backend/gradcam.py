"""
Grad-CAM (Gradient-Weighted Class Activation Mapping) Engine
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

Generates visual explainability heatmaps, acoustic lesion localization,
and ROI bounding boxes for ultrasound scan predictions.
"""

import io
import base64
import numpy as np
import cv2
from PIL import Image, ImageDraw
import torch
import torch.nn as nn


class GradCAMGenerator:
    """Computes Grad-CAM saliency heatmaps for PyTorch CNN architectures."""

    def __init__(self, model: nn.Module, target_layer: nn.Module = None):
        self.model = model
        self.model.eval()
        
        # Auto-detect target layer if not provided
        if target_layer is None:
            if hasattr(model, 'backbone') and hasattr(model.backbone, 'features'):
                # MobileNetV2
                self.target_layer = model.backbone.features[-1]
            elif hasattr(model, 'stage4'):
                # Custom CNN
                self.target_layer = model.stage4
            else:
                # Find last Conv2d layer
                last_conv = None
                for module in model.modules():
                    if isinstance(module, nn.Conv2d):
                        last_conv = module
                self.target_layer = last_conv
        else:
            self.target_layer = target_layer

        self.gradients = []
        self.activations = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations.append(output)
            output.register_hook(lambda grad: self.gradients.append(grad))

        self.target_layer.register_forward_hook(forward_hook)

    def generate(self, input_tensor: torch.Tensor, original_image: Image.Image, target_class_idx: int = None) -> dict:
        """
        Executes Grad-CAM backpropagation and produces:
        - Raw activation heatmap (Base64)
        - Blended Ultrasound + Heatmap overlay (Base64)
        - Estimated Lesion Region-of-Interest (ROI) bounding box
        - Acoustic biomarker summary
        """
        self.gradients.clear()
        self.activations.clear()

        # Ensure tensor requires grad
        if not input_tensor.requires_grad:
            input_tensor = input_tensor.clone().detach().requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)
        if target_class_idx is None:
            target_class_idx = int(torch.argmax(output, dim=1).item())

        self.model.zero_grad()
        target_score = output[0, target_class_idx]
        target_score.backward(retain_graph=True)

        if not self.gradients or not self.activations:
            return None

        # Extract activation and gradient maps
        act = self.activations[0].detach().cpu().numpy()[0]  # Shape: (C, H, W)
        grad = self.gradients[0].detach().cpu().numpy()[0]   # Shape: (C, H, W)

        # Global Average Pooling (GAP) on gradients
        weights = np.mean(grad, axis=(1, 2))  # (C,)
        
        # Weighted combination of feature activation maps
        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * act[i]

        # ReLU on activation map (keep only features that positively correlate with the class)
        cam = np.maximum(cam, 0)
        
        # Normalize to [0, 1]
        max_val = np.max(cam)
        if max_val > 1e-7:
            cam = cam / max_val
        else:
            cam = np.zeros_like(cam)

        orig_w, orig_h = original_image.size
        
        # Resize CAM to match original image dimensions using Bicubic interpolation
        cam_resized = cv2.resize(cam, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)

        # Apply vibrant medical JET colormap (Blue=Cool, Red=Hot lesion hotspot)
        heatmap_uint8 = np.uint8(255 * cam_resized)
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored_heatmap_rgb = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

        # Convert original image to RGB array
        orig_np = np.array(original_image.convert("RGB"), dtype=np.uint8)

        # Alpha Blend: 55% Original Ultrasound + 45% Heatmap
        alpha = 0.45
        blended = np.uint8(orig_np * (1.0 - alpha) + colored_heatmap_rgb * alpha)

        # Extract Lesion Region of Interest (ROI) Bounding Box
        thresh_val = 0.42 * 255
        _, binary_mask = cv2.threshold(heatmap_uint8, int(thresh_val), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        roi_data = None
        annotated_np = blended.copy()

        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            total_area = orig_w * orig_h

            if area > 100:  # Ignore tiny noise artifacts
                x, y, w, h = cv2.boundingRect(largest_contour)
                roi_data = {
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h),
                    "area_pixels": int(area),
                    "area_percentage": round((area / total_area) * 100, 2),
                    "centroid": [int(x + w / 2), int(y + h / 2)]
                }

                # Draw bounding box and crosshair on annotated image
                cv2.rectangle(annotated_np, (x, y), (x + w, y + h), (255, 255, 255), 2)
                cv2.rectangle(annotated_np, (x - 1, y - 1), (x + w + 1, y + h + 1), (220, 38, 38), 1)
                
                # Crosshair at centroid
                cx, cy = roi_data["centroid"]
                cv2.drawMarker(annotated_np, (cx, cy), (255, 255, 255), markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)

        # Encode images to Base64 data URLs
        def to_base64_url(img_array: np.ndarray) -> str:
            pil_img = Image.fromarray(img_array)
            buffered = io.BytesIO()
            pil_img.save(buffered, format="PNG")
            b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            return f"data:image/png;base64,{b64_str}"

        heatmap_b64 = to_base64_url(colored_heatmap_rgb)
        overlay_b64 = to_base64_url(blended)
        annotated_b64 = to_base64_url(annotated_np)

        return {
            "heatmap_data_url": heatmap_b64,
            "overlay_data_url": overlay_b64,
            "annotated_data_url": annotated_b64,
            "roi": roi_data,
            "peak_activation_score": round(float(np.max(cam_resized)), 4),
            "activation_spread_pct": round(float(np.mean(cam_resized > 0.3) * 100), 2)
        }
