import React from 'react';
import { BookOpen, Cpu, ShieldCheck, Layers, FileCode, Compass, Award } from 'lucide-react';

export default function AboutView() {
  return (
    <div className="card">
      <h2 className="card-title">
        <BookOpen size={20} />
        <span>Academic Project Context & Design Overview</span>
      </h2>

      <div style={{ lineHeight: 1.7, fontSize: '15px', color: 'var(--color-text-main)' }}>
        <p style={{ marginBottom: '16px' }}>
          <strong>Project Title:</strong> AI-Based Ovarian Tumor Staging & Classification System — Software/Web Version  
          <br />
          <strong>Subject Code:</strong> BEC785 (Phase 1 Prototype)
        </p>

        {/* Phase 1 Overview */}
        <div style={{ background: '#F8FAFC', padding: '20px', borderRadius: 'var(--radius-md)', border: '1px solid var(--color-border-subtle)', marginBottom: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 700, color: 'var(--color-teal-primary)', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Layers size={18} />
            <span>Scope of Phase 1 Multi-Stage Classification</span>
          </h3>
          <p style={{ fontSize: '14px', color: 'var(--color-text-muted)' }}>
            Phase 1 establishes a complete, self-contained software research prototype running on standard PC/cloud servers, featuring multi-stage tumor discrimination and clinical scoring:
          </p>
          <ul style={{ marginLeft: '20px', marginTop: '8px', fontSize: '14px', color: 'var(--color-text-muted)' }}>
            <li><strong>4 Diagnostic Stages:</strong> Differentiates Benign (Stage 0), Early Stage Localized (Stage I), Moderate Stage (Stage II), and Extreme/Advanced Invasive (Stage III/IV).</li>
            <li><strong>Tumor Staging Severity Score (0-100):</strong> Calibrated continuous severity index mapping acoustic biomarkers to standard oncologic risk bands.</li>
            <li><strong>Full Training Pipeline:</strong> Trained with ultrasound-appropriate data augmentations (probe rotation, gain jitter, mirror view) on 1,160 staged B-mode scans.</li>
            <li><strong>Framework-Agnostic Image Preprocessing:</strong> Decoupled standalone NumPy/PIL normalization pipeline (224×224 RGB).</li>
            <li><strong>FastAPI & ONNXRuntime CPU Engine:</strong> High-speed CPU inference (~5-18 ms/scan) with REST endpoints (`/predict`, `/health`, `/model-info`, `/metrics`).</li>
            <li><strong>Clinical-Modern React Dashboard:</strong> Featuring drag-and-drop ultrasound input, 1-click stage test drive, visual staging meter, and history log.</li>
          </ul>
        </div>

        {/* Staging Severity Scale Reference */}
        <div style={{ background: '#F0F9FF', padding: '20px', borderRadius: 'var(--radius-md)', border: '1px solid #BAE6FD', marginBottom: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 700, color: '#0369A1', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Compass size={18} />
            <span>Tumor Staging Severity Scoring System (0 - 100)</span>
          </h3>
          <div style={{ fontSize: '14px', color: '#0C4A6E', display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px', marginTop: '12px' }}>
            <div style={{ background: '#FFF', padding: '12px', borderRadius: '6px', border: '1px solid #E0F2FE' }}>
              <strong>Stage 0 (Score: 0 – 24):</strong> Minimal risk. Thin smooth walls, anechoic void, posterior enhancement.
            </div>
            <div style={{ background: '#FFF', padding: '12px', borderRadius: '6px', border: '1px solid #E0F2FE' }}>
              <strong>Stage I (Score: 25 – 54):</strong> Mild risk. Small localized lesion (&lt;45mm), single thin septation, focal mural bud.
            </div>
            <div style={{ background: '#FFF', padding: '12px', borderRadius: '6px', border: '1px solid #E0F2FE' }}>
              <strong>Stage II (Score: 55 – 79):</strong> Moderate risk. Multilocular solid-cystic, 2-3 septations, solid papillary excrescences.
            </div>
            <div style={{ background: '#FFF', padding: '12px', borderRadius: '6px', border: '1px solid #E0F2FE' }}>
              <strong>Stage III/IV (Score: 80 – 100):</strong> Critical risk. Large invasive solid mass, thick nodular septa, microcalcifications, deep shadowing.
            </div>
          </div>
        </div>

        {/* Phase 2 Edge Portability */}
        <div style={{ background: '#F0FDF4', padding: '20px', borderRadius: 'var(--radius-md)', border: '1px solid #86EFAC', marginBottom: '24px' }}>
          <h3 style={{ fontSize: '16px', fontWeight: 700, color: '#059669', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={18} />
            <span>Design for Future Phase 2 (Raspberry Pi Edge Device)</span>
          </h3>
          <p style={{ fontSize: '14px', color: '#065F46' }}>
            In Phase 2, the trained model and preprocessing pipeline will be ported to a Raspberry Pi 4/5 edge device. Phase 1 is engineered specifically to ensure seamless portability:
          </p>
          <ol style={{ marginLeft: '20px', marginTop: '8px', fontSize: '14px', color: '#065F46' }}>
            <li><strong>Framework-Agnostic Preprocessing:</strong> Implemented in `preprocessing.py` using NumPy/PIL without framework dependencies.</li>
            <li><strong>Lightweight Parameter Budget:</strong> Total model parameters are 2,388,612 (&lt;10M constraint satisfied), enabling high inference speed on ARM CPUs.</li>
            <li><strong>Exported Bridge Assets:</strong> Standard `.onnx` (opset 18) and `.tflite` model checkpoints are saved in `models/`.</li>
          </ol>
        </div>

        <div className="disclaimer-banner">
          <ShieldCheck size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Academic Disclaimer:</strong> This system is built strictly as a research screening prototype for BEC785. It must never be presented or used as a primary clinical diagnostic tool.
          </div>
        </div>
      </div>
    </div>
  );
}
