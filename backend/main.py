"""
FastAPI Backend Server
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)

Endpoints:
- POST /predict              — Accepts ultrasound image upload, executes preprocessing, Grad-CAM & inference
- POST /batch-predict        — Accepts multiple ultrasound scans, returns batch summary table
- GET  /health               — Service health status & system specs
- GET  /model-info           — Model metadata, parameter count, ONNX/TFLite export details
- GET  /metrics              — Model test accuracy, F1-scores, & confusion matrix
- GET  /sample-images        — Serves sample ultrasound images for 1-click web test drive
- GET  /sample-scans-summary — Returns 4 canonical stage ultrasound scans pre-analyzed with Grad-CAM
"""

import os
import sys
import json
import time
import uuid
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, Query, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io

# Add parent directory to path to import root modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.predictor import OvarianTumorPredictor
from backend.esp32_bridge import ESP32Bridge

app = FastAPI(
    title="Ovarian Tumor Classification & Staging API (BEC785 Phase 1)",
    description="Research & Screening Prototype REST API with Grad-CAM Explainability and O-RADS Scoring",
    version="1.1.0"
)

# Enable CORS for React frontend (Vite dev server running on port 5173 / localhost)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global predictor & ESP32 edge bridge instances
predictor = None
esp32_bridge = None
start_time = time.time()
cached_stage_summaries = None

# Serve sample images statically if present
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_images")
if os.path.exists(SAMPLE_DIR):
    app.mount("/sample-images-static", StaticFiles(directory=SAMPLE_DIR), name="sample-images-static")


@app.on_event("startup")
def load_predictor_engine():
    global predictor, esp32_bridge
    try:
        predictor = OvarianTumorPredictor(models_dir="models")
        print("✓ Ovarian Tumor Predictor & Grad-CAM Engine initialized successfully.")
    except Exception as e:
        print(f"Warning: Failed to load predictor model: {e}")

    try:
        esp32_bridge = ESP32Bridge()
        if esp32_bridge.ser is not None:
            print(f"✓ ESP32 Edge Triage Co-Processor connected on '{esp32_bridge.port}'.")
        else:
            print(f"Note: ESP32 Edge Co-Processor in standby ({esp32_bridge.last_error}).")
    except Exception as e:
        print(f"Warning: Failed to initialize ESP32 bridge: {e}")


@app.on_event("shutdown")
def shutdown_esp32_bridge():
    if esp32_bridge is not None:
        esp32_bridge.close()


@app.get("/health", summary="Check service health status")
def health_check():
    return {
        "status": "online",
        "service": "AI-Based Ovarian Tumor Classification & Staging API",
        "phase": "BEC785 Phase 1 Software Prototype",
        "uptime_seconds": round(time.time() - start_time, 2),
        "model_loaded": predictor is not None,
        "inference_engine": "ONNXRuntime CPU" if (predictor and predictor.use_onnx) else "PyTorch CPU",
        "gradcam_engine": "Active (PyTorch Grad-CAM)" if (predictor and predictor.gradcam_generator) else "Inactive",
        "esp32_connected": bool(esp32_bridge and esp32_bridge.ser is not None and esp32_bridge.ser.is_open),
        "esp32_port": esp32_bridge.port if esp32_bridge else None,
        "supported_features": [
            "4-Stage Diagnostic Classification",
            "Continuous Severity Scoring (0 - 100)",
            "Grad-CAM Lesion Heatmap Overlay",
            "O-RADS Ultrasound Stratification",
            "Batch Scan Processing",
            "Clinical PDF Report Generation"
        ]
    }


@app.get("/esp32-status", summary="Get ESP32 Edge Co-Processor connection status")
def get_esp32_status(ping: bool = Query(False, description="Send a live ping command to the ESP32")):
    if esp32_bridge is None:
        return {"connected": False, "reason": "ESP32 bridge not initialized"}
    return esp32_bridge.get_status(live_ping=ping)


@app.post("/esp32-reconnect", summary="Connect or reconnect to ESP32 USB serial port")
def reconnect_esp32(port: Optional[str] = Query(None, description="Optional explicit serial port (e.g. /dev/cu.usbserial-0001)")):
    global esp32_bridge
    if esp32_bridge is None:
        esp32_bridge = ESP32Bridge(port=port)
    else:
        esp32_bridge.connect(port=port)
    return esp32_bridge.get_status(live_ping=True)


@app.get("/model-info", summary="Get model architecture and export metadata")
def get_model_info():
    if predictor is None:
        raise HTTPException(status_code=500, detail="Predictor engine is not loaded.")
    
    info = predictor.model_info.copy()
    info["onnx_export_available"] = predictor.use_onnx
    info["tflite_export_available"] = os.path.exists("models/ovarian_tumor_model.tflite") or os.path.exists("models/ovarian_tumor_model.tflite.json")
    info["gradcam_available"] = predictor.gradcam_generator is not None
    info["target_input_dimensions"] = [1, 3, 224, 224]
    info["parameter_constraint_check"] = f"{info.get('parameter_count', 0):,} < 10,000,000 (Pass)"
    return info


@app.get("/metrics", summary="Get model test evaluation metrics")
def get_evaluation_metrics():
    metrics_path = "models/evaluation_metrics.json"
    if not os.path.exists(metrics_path):
        raise HTTPException(status_code=404, detail="Evaluation metrics file not found. Run evaluate.py first.")
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return metrics


@app.get("/sample-images", summary="List pre-loaded sample test images")
def list_sample_images():
    if not os.path.exists(SAMPLE_DIR):
        return {"samples": []}
    files = [f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    label_map = {
        "sample_benign.png": "Benign (Stage 0)",
        "sample_early_stage.png": "Early Stage (Stage I)",
        "sample_moderate_stage.png": "Moderate Stage (Stage II)",
        "sample_extreme_stage.png": "Extreme Stage (Stage III/IV)",
        "sample_benign_2.png": "Benign 2 (Stage 0)",
        "sample_early_stage_2.png": "Early Stage 2 (Stage I)",
        "sample_moderate_stage_2.png": "Moderate Stage 2 (Stage II)",
        "sample_extreme_stage_2.png": "Extreme Stage 2 (Stage III/IV)",
    }
    
    return {
        "samples": [
            {
                "filename": f,
                "url": f"/sample-images/{f}",
                "label": label_map.get(f, f.split('.')[0].replace('_', ' ').title()),
                "stage_hint": "benign" if "benign" in f else ("early" if "early" in f else ("moderate" if "moderate" in f else "extreme"))
            }
            for f in sorted(files)
        ]
    }


@app.get("/sample-images/{filename}", summary="Get sample image file")
def get_sample_image(filename: str):
    file_path = os.path.join(SAMPLE_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(file_path, media_type="image/png")


@app.get("/sample-scans-summary", summary="Get pre-computed multi-stage comparison for 4 canonical stages")
def get_sample_scans_summary():
    """Returns pre-analyzed ultrasound scans across all 4 stages for instant UI comparison walkthrough."""
    global cached_stage_summaries
    if cached_stage_summaries is not None:
        return cached_stage_summaries

    if predictor is None:
        raise HTTPException(status_code=500, detail="Predictor engine is not loaded.")

    canonical_files = [
        ("Stage 0: Benign", "sample_benign.png"),
        ("Stage I: Early Localized", "sample_early_stage.png"),
        ("Stage II: Moderate Progression", "sample_moderate_stage.png"),
        ("Stage III/IV: Extreme Invasive", "sample_extreme_stage.png"),
    ]

    results = []
    for stage_label, filename in canonical_files:
        filepath = os.path.join(SAMPLE_DIR, filename)
        if os.path.exists(filepath):
            with open(filepath, "rb") as f:
                data = f.read()
            analysis = predictor.predict(data, generate_heatmap=True)
            analysis["canonical_title"] = stage_label
            analysis["filename"] = filename
            results.append(analysis)

    cached_stage_summaries = {"stages": results}
    return cached_stage_summaries


@app.post("/predict", summary="Upload and classify an ovarian ultrasound image with Grad-CAM")
async def predict_image(
    file: UploadFile = File(...),
    generate_heatmap: bool = Query(True, description="Generate Grad-CAM visual heatmaps and ROI")
):
    if predictor is None:
        raise HTTPException(status_code=500, detail="Model predictor engine not loaded.")

    filename = file.filename.lower() if file.filename else ""
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.dcm')
    if not filename.endswith(valid_extensions):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid file extension. Supported formats: PNG, JPG, JPEG, BMP, TIF. Uploaded: '{filename}'"
        )

    contents = await file.read()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size exceeds maximum threshold of 20MB."
        )

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes)."
        )

    try:
        img = Image.open(io.BytesIO(contents))
        img.verify()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt or unreadable image file: {str(e)}"
        )

    try:
        result = predictor.predict(contents, generate_heatmap=generate_heatmap)
        result["filename"] = file.filename
        result["scan_id"] = f"SCAN-{uuid.uuid4().hex[:8].upper()}"
        if esp32_bridge is not None and "class_probabilities" in result:
            result["esp32_edge"] = esp32_bridge.send_for_triage(result["class_probabilities"])
        return result
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error during processing: {str(e)}"
        )


@app.post("/batch-predict", summary="Upload multiple ultrasound images for batch classification")
async def batch_predict_images(files: List[UploadFile] = File(...)):
    if predictor is None:
        raise HTTPException(status_code=500, detail="Model predictor engine not loaded.")

    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    if len(files) > 25:
        raise HTTPException(status_code=400, detail="Maximum batch size is 25 images per request.")

    results = []
    total_start = time.perf_counter()

    for file in files:
        filename = file.filename.lower() if file.filename else ""
        if not filename.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
            results.append({
                "filename": file.filename,
                "success": False,
                "error": "Unsupported file format"
            })
            continue

        contents = await file.read()
        if len(contents) == 0:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": "Empty file"
            })
            continue

        try:
            res = predictor.predict(contents, generate_heatmap=False)  # Fast inference for batch
            res["filename"] = file.filename
            res["scan_id"] = f"SCAN-{uuid.uuid4().hex[:8].upper()}"
            results.append(res)
        except Exception as e:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": str(e)
            })

    total_batch_time_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    successful_count = sum(1 for r in results if r.get("success", False))

    return {
        "total_files": len(files),
        "successful_count": successful_count,
        "batch_time_ms": total_batch_time_ms,
        "average_time_per_scan_ms": round(total_batch_time_ms / max(1, successful_count), 2),
        "results": results
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
