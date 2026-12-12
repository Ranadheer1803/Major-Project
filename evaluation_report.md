# AI-Based Ovarian Tumor Classification System — Evaluation Report
**Subject Code:** BEC785 (Phase 1 Software Prototype)  
**Date:** September 2026  

---

## 1. Executive Summary
This evaluation report documents the empirical performance, classification metrics, and CPU latency of the Phase 1 software prototype for automated ovarian tumor screening from ultrasound imagery.

> [!IMPORTANT]  
> **DISCLAIMER:** This software system is an academic research and screening prototype. It is NOT a clinical diagnostic tool and must not be used for primary clinical diagnosis or medical decision making.

---

## 2. Model Architecture & Specifications
- **Backbone Architecture:** MOBILENETV2
- **Trainable Parameter Count:** 2,388,612 (<10M constraint satisfied)
- **Input Tensor Dimensions:** `1 x 3 x 224 x 224` (RGB Normalized)
- **Output Classes:** Benign, Early_stage, Extreme_stage, Moderate_stage
- **Quantization Readiness:** Fully structured for ONNX & INT8 TFLite export (Phase 2 Edge Deployment)

---

## 3. Overall Performance Metrics
| Metric | Result | Target Benchmark | Status |
| :--- | :--- | :--- | :--- |
| **Test Accuracy** | **100.0%** | > 85.0% | PASS |
| **Mean Latency (CPU)** | **16.51 ms** | < 100 ms | PASS |
| **95th Percentile Latency** | **17.58 ms** | < 150 ms | PASS |
| **Total Test Evaluated** | **180 images** | — | Verified |

---

## 4. Per-Class Precision, Recall & F1-Scores
| Class Label | Precision | Recall | F1-Score | Sample Count |
| :--- | :--- | :--- | :--- | :--- |
| **Benign** | 100.0% | 100.0% | **100.0%** | 45 |
| **Early_stage** | 100.0% | 100.0% | **100.0%** | 45 |
| **Extreme_stage** | 100.0% | 100.0% | **100.0%** | 45 |
| **Moderate_stage** | 100.0% | 100.0% | **100.0%** | 45 |

---

## 5. Confusion Matrix
```
Actual \ Pred             benign     early_stage    extreme_stag    moderate_sta
benign                        45               0               0               0
early_stage                    0              45               0               0
extreme_stage                  0               0              45               0
moderate_stage                 0               0               0              45
```

---

## 6. Phase 2 Edge Portability Analysis (Raspberry Pi)
1. **Preprocessing Decoupling:** Preprocessing logic is implemented in a standalone, framework-agnostic NumPy module (`preprocessing.py`), eliminating external web backend dependencies.
2. **Model Footprint:** Model parameters count is 2,388,612, comfortably fitting within Raspberry Pi 4 (1GB+ RAM) memory constraints.
3. **ONNX / TFLite Interchange:** Model exports cleanly to `.onnx` and `.tflite` format for ONNXRuntime ARM execution.

