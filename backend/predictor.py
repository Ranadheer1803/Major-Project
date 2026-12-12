"""
FastAPI Inference Engine & Model Predictor with Tumor Staging, Grad-CAM & Scoring
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

Runs fast CPU inference using ONNXRuntime or PyTorch, integrated with:
- Framework-agnostic preprocessing (224x224 RGB)
- Continuous Tumor Staging Severity Score (0 - 100)
- Visual Explainability (Grad-CAM Saliency Heatmaps & ROI Bounding Boxes)
- O-RADS / IOTA Clinical Biomarker Alignment
"""

import os
import io
import json
import time
import base64
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image

from preprocessing import preprocess_image, get_image_metadata, load_image, TARGET_SIZE
from model_architecture import create_model
from backend.gradcam import GradCAMGenerator


STAGE_TAXONOMY = {
    "benign": {
        "stage_code": "Stage 0",
        "stage_title": "Benign / Non-Tumorous",
        "orads_category": "O-RADS 2 (Almost Certainly Benign, <1% Risk)",
        "score_range": [0, 24],
        "risk_level": "Minimal Risk (Benign / Non-Malignant)",
        "risk_color": "green",
        "staging_grade": "Stage 0 (Minimal Risk: 0-24)",
        "clinical_features": [
            "Thin, well-circumscribed hyperechoic capsule (<3mm)",
            "Pure anechoic acoustic fluid void without internal echoes",
            "Strong posterior acoustic enhancement",
            "Zero solid papillary excrescences, zero septations"
        ],
        "clinical_recommendation": "Routine annual gynecologic surveillance. No acute oncologic intervention required."
    },
    "early_stage": {
        "stage_code": "Stage I",
        "stage_title": "Early Stage Localized Tumor",
        "orads_category": "O-RADS 3 (Low Risk of Malignancy, 1-10% Risk)",
        "score_range": [25, 54],
        "risk_level": "Mild Risk (Early Localized Tumor)",
        "risk_color": "blue",
        "staging_grade": "Stage I (Early Localized: 25-54)",
        "clinical_features": [
            "Localized lesion confined to ovary (<45mm)",
            "Mild mural thickening with focal micro-budding (<4mm)",
            "Single thin internal septation (<2mm)",
            "Low-level internal acoustic debris with minimal shadowing"
        ],
        "clinical_recommendation": "Recommend transvaginal ultrasound follow-up in 6-8 weeks and serum CA-125 / HE4 biomarker evaluation."
    },
    "moderate_stage": {
        "stage_code": "Stage II",
        "stage_title": "Moderate Stage Tumor",
        "orads_category": "O-RADS 4 (Intermediate Risk of Malignancy, 10-50% Risk)",
        "score_range": [55, 79],
        "risk_level": "Moderate / Elevated Risk (Multilocular Tumor)",
        "risk_color": "amber",
        "staging_grade": "Stage II (Moderate Progression: 55-79)",
        "clinical_features": [
            "Multilocular cystic-solid lesion (50-70mm)",
            "Multiple distinct internal septations (2-3 thicker septa)",
            "Solid papillary excrescences (8-14mm) into cyst fluid",
            "Heterogeneous acoustic echogenicity with partial shadowing"
        ],
        "clinical_recommendation": "Recommend comprehensive Pelvic MRI with contrast and multidisciplinary Gynecologic Oncology consultation."
    },
    "extreme_stage": {
        "stage_code": "Stage III/IV",
        "stage_title": "Extreme / Advanced Invasive Tumor",
        "orads_category": "O-RADS 5 (High Risk of Malignancy, ≥50% Risk)",
        "score_range": [80, 100],
        "risk_level": "Critical / High Suspicion (Advanced Invasive Mass)",
        "risk_color": "red",
        "staging_grade": "Stage III/IV (Extreme Invasive: 80-100)",
        "clinical_features": [
            "Large invasive solid-dominant mass (>70mm) with irregular spiculations",
            "Thick nodular septations (>5mm) with fibrovascular core",
            "Multiple prominent solid papillary excrescences (>4)",
            "Bright hyperechoic microcalcifications (punctate foci)",
            "Dense acoustic shadowing bands & simulated peritoneal fluid disruption"
        ],
        "clinical_recommendation": "Urgent referral to Gynecologic Oncology. Recommend contrast-enhanced CT/MRI of abdomen & pelvis and immediate surgical staging planning."
    }
}


def calculate_staging_score(probs: np.ndarray, classes: list, top_class: str, confidence: float) -> float:
    """
    Computes calibrated Tumor Staging Severity Score on a continuous 0 to 100 scale.
    Weights each class by its clinical severity center and scales within the predicted staging band.
    """
    class_weights = {
        "benign": 8.0,
        "early_stage": 39.5,
        "moderate_stage": 67.0,
        "extreme_stage": 92.0
    }
    
    # Compute probability-weighted base score
    weighted_score = sum(probs[i] * class_weights.get(cls, 50.0) for i, cls in enumerate(classes))
    
    # Bound and calibrate tightly within designated stage window
    if top_class == "benign":
        # Score window: 0 - 24
        score = min(24.0, max(2.0, (1.0 - confidence) * 16.0 + weighted_score * 0.7))
    elif top_class == "early_stage":
        # Score window: 25 - 54
        score = min(54.0, max(25.0, 25.0 + (confidence * 22.0) + (weighted_score - 39.5) * 0.3))
    elif top_class == "moderate_stage":
        # Score window: 55 - 79
        score = min(79.0, max(55.0, 55.0 + (confidence * 19.0) + (weighted_score - 67.0) * 0.25))
    elif top_class == "extreme_stage":
        # Score window: 80 - 100
        score = min(100.0, max(80.0, 80.0 + (confidence * 16.0) + (weighted_score - 92.0) * 0.2))
    else:
        score = float(np.clip(weighted_score, 0.0, 100.0))
        
    return round(float(score), 1)


class OvarianTumorPredictor:
    """Predictor wrapper supporting ONNXRuntime, PyTorch, Grad-CAM, and O-RADS staging."""

    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.model_info_path = os.path.join(models_dir, "model_info.json")
        self.onnx_path = os.path.join(models_dir, "ovarian_tumor_model.onnx")
        self.pt_path = os.path.join(models_dir, "ovarian_tumor_model.pt")

        if not os.path.exists(self.model_info_path):
            raise FileNotFoundError(f"Model metadata not found at '{self.model_info_path}'")

        with open(self.model_info_path, "r") as f:
            self.model_info = json.load(f)

        self.classes = self.model_info.get("classes", ["benign", "early_stage", "extreme_stage", "moderate_stage"])
        self.num_classes = len(self.classes)
        self.model_name = self.model_info.get("model_name", "mobilenetv2")

        # Initialize PyTorch Model for Grad-CAM explainability
        self.device = torch.device("cpu")
        self.torch_model = None
        self.gradcam_generator = None

        if os.path.exists(self.pt_path):
            try:
                print(f"Loading PyTorch Model Checkpoint for Grad-CAM: '{self.pt_path}'")
                self.torch_model = create_model(self.model_name, num_classes=self.num_classes, pretrained=False)
                self.torch_model.load_state_dict(torch.load(self.pt_path, map_location=self.device))
                self.torch_model.eval()
                self.gradcam_generator = GradCAMGenerator(self.torch_model)
                print("✓ Grad-CAM Explainability Engine loaded.")
            except Exception as e:
                print(f"Warning: Could not initialize Grad-CAM engine: {e}")

        # Initialize ONNX Runtime Session for fast CPU inference
        self.use_onnx = os.path.exists(self.onnx_path)
        self.ort_session = None
        if self.use_onnx:
            try:
                print(f"Loading ONNX Runtime Session: '{self.onnx_path}'")
                self.ort_session = ort.InferenceSession(self.onnx_path, providers=['CPUExecutionProvider'])
                self.input_name = self.ort_session.get_inputs()[0].name
            except Exception as e:
                print(f"Warning: ONNX Runtime initialization failed: {e}. Falling back to PyTorch.")
                self.use_onnx = False

    def predict(self, image_bytes: bytes, generate_heatmap: bool = True) -> dict:
        """
        Processes image bytes and executes model inference with:
        - Stage classification & continuous severity score (0 - 100)
        - Visual explainability (Grad-CAM saliency heatmaps & lesion ROI)
        - High-resolution data URLs for frontend visualization and PDF report generation
        """
        # Validate image format and get metadata
        metadata = get_image_metadata(image_bytes)
        pil_image = load_image(image_bytes)

        # Preprocess using framework-agnostic pipeline
        start_t = time.perf_counter()
        input_tensor_np = preprocess_image(image_bytes, format_layout="NCHW")

        if self.use_onnx and self.ort_session is not None:
            ort_inputs = {self.input_name: input_tensor_np}
            raw_logits = self.ort_session.run(None, ort_inputs)[0]
            # Softmax calculation
            exp_logits = np.exp(raw_logits - np.max(raw_logits, axis=1, keepdims=True))
            probs = (exp_logits / np.sum(exp_logits, axis=1, keepdims=True))[0]
        else:
            with torch.no_grad():
                input_tensor = torch.from_numpy(input_tensor_np)
                outputs = self.torch_model(input_tensor)
                probs = torch.softmax(outputs, dim=1).numpy()[0]

        inference_time_ms = (time.perf_counter() - start_t) * 1000.0

        top_idx = int(np.argmax(probs))
        predicted_class = self.classes[top_idx]
        confidence = float(probs[top_idx])

        # Stage Taxonomy Mapping
        stage_meta = STAGE_TAXONOMY.get(predicted_class, {
            "stage_code": "Unknown",
            "stage_title": predicted_class.replace('_', ' ').title(),
            "orads_category": "Indeterminate Risk",
            "score_range": [0, 100],
            "risk_level": "Undetermined Risk",
            "risk_color": "amber",
            "staging_grade": "Indeterminate",
            "clinical_features": ["General ultrasound acoustic attenuation"],
            "clinical_recommendation": "Review with specialized imaging."
        })

        # Calculate Calibrated Tumor Staging Score (0 - 100)
        staging_score = calculate_staging_score(probs, self.classes, predicted_class, confidence)
        prob_dict = {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(self.classes)}
        
        is_tumor = predicted_class != "benign"

        # Generate Grad-CAM Visual Heatmap & Lesion ROI Localization
        gradcam_data = None
        if generate_heatmap and self.gradcam_generator is not None:
            try:
                tensor_grad = torch.from_numpy(input_tensor_np).requires_grad_(True)
                gradcam_data = self.gradcam_generator.generate(
                    input_tensor=tensor_grad,
                    original_image=pil_image,
                    target_class_idx=top_idx
                )
            except Exception as e:
                print(f"Warning: Grad-CAM generation error: {e}")

        # Convert original image to Base64 data URL for frontend & PDF export
        orig_buffer = io.BytesIO()
        pil_image.save(orig_buffer, format="PNG")
        orig_b64 = base64.b64encode(orig_buffer.getvalue()).decode("utf-8")
        original_image_url = f"data:image/png;base64,{orig_b64}"

        return {
            "success": True,
            "predicted_class": predicted_class,
            "tumor_detected": is_tumor,
            "tumor_stage": stage_meta["stage_code"],
            "stage_title": stage_meta["stage_title"],
            "orads_category": stage_meta.get("orads_category", "O-RADS Evaluation"),
            "staging_score": staging_score,
            "staging_grade": stage_meta["staging_grade"],
            "confidence": round(confidence, 4),
            "confidence_percentage": f"{confidence * 100:.2f}%",
            "risk_level": stage_meta["risk_level"],
            "risk_color": stage_meta["risk_color"],
            "clinical_features": stage_meta["clinical_features"],
            "clinical_recommendation": stage_meta["clinical_recommendation"],
            "class_probabilities": prob_dict,
            "inference_time_ms": round(inference_time_ms, 2),
            "original_resolution": [metadata["original_width"], metadata["original_height"]],
            "preprocessed_tensor_shape": list(input_tensor_np.shape),
            "inference_backend": "ONNXRuntime CPU" if (self.use_onnx and self.ort_session is not None) else "PyTorch CPU",
            "original_image_url": original_image_url,
            "gradcam": gradcam_data,
            "disclaimer": "Academic research and screening prototype (BEC785) — not a substitute for clinical diagnostic decision-making."
        }
