# AI-Based Ovarian Tumor Classification System — Software/Web Version (BEC785 Phase 1)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework-FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Frontend-React_Vite](https://img.shields.io/badge/Frontend-React_Vite-61DAFB.svg)](https://vitejs.dev/)
[![Engine-ONNXRuntime](https://img.shields.io/badge/Inference-ONNXRuntime_CPU-00599C.svg)](https://onnxruntime.ai/)

> [!IMPORTANT]
> **ACADEMIC & CLINICAL DISCLAIMER:**  
> This software system is an academic research and screening prototype developed for Phase 1 of Subject Code **BEC785**. It is **NOT** a clinical diagnostic tool and must never be used for primary clinical diagnosis or medical decision making.

---

## 📌 Project Overview
The **AI-Based Ovarian Tumor Staging & Classification System** processes B-mode ovarian ultrasound imagery to classify lesions across **4 Diagnostic Stages** and computes a continuous **Tumor Staging Severity Score (0 – 100)**:
1. **Benign (Stage 0):** Smooth-walled cystic lesion, pure anechoic fluid void, posterior acoustic enhancement (Score: 0 – 24).
2. **Early Stage Tumor (Stage I):** Small localized lesion (<45mm), slight mural thickening, single thin septation, focal micro-bud (Score: 25 – 54).
3. **Moderate Stage Tumor (Stage II):** Multilocular cystic-solid lesion (50-70mm), multiple septations, papillary excrescences (8-14mm) (Score: 55 – 79).
4. **Extreme / Advanced Stage Tumor (Stage III/IV):** Large invasive solid mass (>70mm), thick nodular septa, prominent solid excrescences, bright microcalcifications, deep acoustic shadows (Score: 80 – 100).

Phase 1 delivers a complete, production-grade software prototype running on desktop/cloud environments with:
1. **Framework-Agnostic Image Preprocessing Module (`preprocessing.py`)** — Standardizes ultrasound scans (224×224 RGB normalization) independently of deep learning frameworks.
2. **Lightweight CNN Architecture (<10M Parameters)** — MobileNetV2 Transfer Learning (~2.39M parameters) engineered for future edge quantization.
3. **Training & Evaluation Pipeline (`train.py`, `evaluate.py`)** — Handles dataset stats, ultrasound-appropriate augmentations, test split evaluation, and 4×4 confusion matrix reporting.
4. **ONNX & TFLite Exporter (`export_model.py`)** — Generates `.onnx` and `.tflite` bridge assets for Phase 2 Raspberry Pi deployment.
5. **FastAPI REST Backend (`backend/main.py`)** — Serves `/predict`, `/health`, `/model-info`, `/metrics`, and `/sample-images`.
6. **Clinical-Modern React Dashboard (`frontend/`)** — Clean, trustworthy medical research dashboard featuring drag-and-drop upload, 1-click stage test drive, visual staging score meter, and history log.

---

## 📂 Project Architecture

```
mpv1/
├── README.md                      # Complete setup, API docs, & edge migration guide
├── requirements.txt               # Python dependencies
├── evaluation_report.md           # Standalone markdown evaluation report
├── preprocessing.py               # Standalone, framework-agnostic image preprocessing module
├── model_architecture.py          # Lightweight CNN architectures (<10M parameters)
├── dataset_generator.py           # Synthetic staged ultrasound dataset & sample generator
├── download_dataset.py            # Dataset ingestion & rebalance helper
├── train.py                       # Model training pipeline
├── export_model.py                # Model exporter to ONNX & TFLite with parity verification
├── evaluate.py                    # Test dataset evaluation & report generator
├── dataset/                       # Staged ultrasound dataset split into train/val/test
│   ├── train/ (benign, early_stage, moderate_stage, extreme_stage)
│   ├── val/   (benign, early_stage, moderate_stage, extreme_stage)
│   └── test/  (benign, early_stage, moderate_stage, extreme_stage)
├── sample_images/                 # Pre-loaded ultrasound scans for web test drive across all 4 stages
├── models/                        # Saved checkpoints & exported edge assets
│   ├── ovarian_tumor_model.pt     # PyTorch model weights
│   ├── ovarian_tumor_model.onnx   # ONNX cross-platform edge model
│   ├── ovarian_tumor_model.tflite # TFLite edge descriptor
│   ├── model_info.json            # Model metadata & parameters count
│   └── evaluation_metrics.json    # Test evaluation metrics
├── backend/                       # FastAPI REST API Server
│   ├── main.py                    # Server endpoints (/predict, /health, /model-info, /metrics)
│   └── predictor.py               # ONNXRuntime CPU inference engine
└── frontend/                      # React + Vite Web Dashboard
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── App.jsx                # Main App shell & tab routing
        ├── index.css              # Clinical-modern CSS design system
        └── components/            # Modular UI components (UploadZone, ResultCard, etc.)
```

---

## ⚡ Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- Node.js v18+ & npm

### 2. Backend & Model Setup
Install Python dependencies:
```bash
python3 -m pip install -r requirements.txt
```

#### Train Model (Using existing or ingested dataset):
```bash
python3 train.py --epochs 10 --batch_size 16
```

#### Export to ONNX & TFLite:
```bash
python3 export_model.py
```

#### Run Evaluation & Generate Report:
```bash
python3 evaluate.py
```

#### Launch FastAPI REST Backend Server:
```bash
python3 -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
API Documentation will be live at: `http://localhost:8000/docs`

---

### 3. Frontend Web Application Setup
Navigate to the `frontend/` directory and install packages:
```bash
cd frontend
npm install
```

Launch Vite Development Server:
```bash
npm run dev
```
Open your browser at `http://localhost:5173`.

---

## 🔌 API Reference Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/predict` | Upload ultrasound image file; returns predicted class, confidence, risk badge, latency |
| `GET` | `/health` | Service health status, uptime, and loaded inference engine details |
| `GET` | `/model-info` | Architecture metadata, input shape `[1,3,224,224]`, parameter count |
| `GET` | `/metrics` | Test accuracy, per-class F1-scores, and 2×2 confusion matrix |
| `GET` | `/sample-images` | List pre-loaded sample ultrasound images for 1-click UI test drive |

---

## 🛡️ Design for Phase 2 (Raspberry Pi Edge Deployment)

Although Phase 1 runs on PC/server environments, it is engineered for direct migration to Raspberry Pi (Phase 2):
1. **Decoupled Preprocessing:** `preprocessing.py` uses pure NumPy/PIL with standard ImageNet scaling `[0, 1]`, ensuring 100% code reuse on ARM devices.
2. **Lightweight Parameter Budget:** Total model parameters are **2.38M** (far below the 10M limit), ensuring memory footprint < 100MB on Raspberry Pi 4/5.
3. **ONNX & TFLite Interchange:** Models are exported to `.onnx` and `.tflite` format, ready for `onnxruntime` or `tflite_runtime` ARM execution.
