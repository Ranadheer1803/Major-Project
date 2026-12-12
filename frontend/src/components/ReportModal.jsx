import React from 'react';
import { Printer, X, ShieldCheck, Compass, CheckCircle2, AlertTriangle, FileText } from 'lucide-react';

export default function ReportModal({ result, onClose }) {
  if (!result) return null;

  const handlePrint = () => {
    window.print();
  };

  const scanId = result.scan_id || `SCAN-${Math.random().toString(36).substring(2, 9).toUpperCase()}`;
  const currentDate = new Date().toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit'
  });

  const originalImg = result.original_image_url || result.previewUrl;
  const overlayImg = result.gradcam?.overlay_data_url || result.gradcam?.heatmap_data_url || originalImg;

  return (
    <div className="modal-backdrop">
      <div className="modal-container printable-report-modal">
        {/* Modal Action Bar (Hidden in Print) */}
        <div className="modal-action-bar no-print">
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <FileText size={18} color="var(--color-teal-primary)" />
            <h3 style={{ fontSize: '16px', fontWeight: 700 }}>Clinical Screening Report Preview</h3>
          </div>
          <div style={{ display: 'flex', gap: '10px' }}>
            <button className="btn-primary" onClick={handlePrint}>
              <Printer size={16} />
              <span>Print / Save as PDF</span>
            </button>
            <button className="btn-secondary" onClick={onClose}>
              <X size={16} />
              <span>Close</span>
            </button>
          </div>
        </div>

        {/* Printable Document Body */}
        <div className="clinical-report-document" id="printable-report">
          {/* Institution Header */}
          <div className="report-header">
            <div>
              <div className="report-inst-title">OVARIAN ONCOLOGY SCREENING & ULTRASOUND STAGING LABORATORY</div>
              <div className="report-sub-title">Automated AI Diagnostic Research Evaluation System — Subject BEC785 Phase 1</div>
            </div>
            <div className="report-badge-id">
              <span className="badge-label">REPORT ID</span>
              <span className="badge-val">{scanId}</span>
            </div>
          </div>

          <hr className="report-divider" />

          {/* Scan & Patient Metadata Strip */}
          <div className="report-meta-grid">
            <div>
              <span className="meta-field-label">Evaluation Date:</span>
              <strong className="meta-field-value">{currentDate}</strong>
            </div>
            <div>
              <span className="meta-field-label">Ultrasound Source:</span>
              <strong className="meta-field-value">{result.filename || 'B-Mode Ultrasound'}</strong>
            </div>
            <div>
              <span className="meta-field-label">Acoustic Matrix:</span>
              <strong className="meta-field-value">
                {result.original_resolution ? `${result.original_resolution[0]} × ${result.original_resolution[1]} px` : '224 × 224 px'}
              </strong>
            </div>
            <div>
              <span className="meta-field-label">Engine & Latency:</span>
              <strong className="meta-field-value">
                {result.inference_backend || 'ONNXRuntime CPU'} ({result.inference_time_ms || 18.2} ms)
              </strong>
            </div>
          </div>

          {/* Primary Assessment Banner */}
          <div className={`report-assessment-box ${result.predicted_class}`}>
            <div className="assessment-main">
              <span className="assessment-label">Diagnostic Staging Classification</span>
              <span className="assessment-title">{result.stage_title || 'Staged Ovarian Lesion'}</span>
              <span className="assessment-grade">{result.staging_grade}</span>
            </div>

            <div className="assessment-stats">
              <div className="score-block">
                <span className="score-label">Tumor Severity Index</span>
                <span className="score-number">{result.staging_score} <small>/ 100</small></span>
              </div>
              <div className="orads-block">
                <span className="score-label">O-RADS Stratification</span>
                <span className="orads-tag">{result.orads_category || 'O-RADS Staging'}</span>
              </div>
            </div>
          </div>

          {/* Dual Ultrasound Scans: Original B-Mode & Grad-CAM Heatmap */}
          <div className="report-scans-row">
            <div className="report-scan-card">
              <div className="scan-caption">Figure 1: Input B-Mode Ovarian Ultrasound</div>
              <img src={originalImg} alt="Original Ultrasound" className="report-img" />
            </div>

            <div className="report-scan-card">
              <div className="scan-caption">Figure 2: AI Grad-CAM Lesion Saliency Heatmap & ROI</div>
              <img src={overlayImg} alt="Grad-CAM Overlay" className="report-img" />
              {result.gradcam?.roi && (
                <div className="scan-subcaption">
                  Localized Lesion ROI: {result.gradcam.roi.area_percentage}% of field ({result.gradcam.roi.width}×{result.gradcam.roi.height} px)
                </div>
              )}
            </div>
          </div>

          {/* Key Ultrasound Acoustic Biomarkers */}
          <div className="report-section">
            <h4 className="section-title">Acoustic Biomarkers & Morphological Characteristics</h4>
            <div className="report-features-list">
              {(result.clinical_features || []).map((feat, i) => (
                <div key={i} className="report-feature-item">
                  <CheckCircle2 size={15} color="#0D9488" style={{ flexShrink: 0 }} />
                  <span>{feat}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Class Probability Distribution Table */}
          {result.class_probabilities && (
            <div className="report-section">
              <h4 className="section-title">Multi-Class Probability Distribution</h4>
              <table className="report-table">
                <thead>
                  <tr>
                    <th>Diagnostic Stage Category</th>
                    <th>Score Band</th>
                    <th>Assigned Probability</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(result.class_probabilities).map(([stKey, prob]) => {
                    const isTop = stKey === result.predicted_class;
                    const stageNames = {
                      benign: 'Stage 0: Benign / Non-Tumorous',
                      early_stage: 'Stage I: Early Localized Tumor',
                      moderate_stage: 'Stage II: Moderate Multilocular Tumor',
                      extreme_stage: 'Stage III/IV: Extreme Invasive Tumor'
                    };
                    const stageScores = {
                      benign: '0 – 24',
                      early_stage: '25 – 54',
                      moderate_stage: '55 – 79',
                      extreme_stage: '80 – 100'
                    };
                    return (
                      <tr key={stKey} className={isTop ? 'highlight-row' : ''}>
                        <td><strong>{stageNames[stKey] || stKey}</strong></td>
                        <td>{stageScores[stKey]}</td>
                        <td><strong>{(prob * 100).toFixed(2)}%</strong></td>
                        <td>{isTop ? '★ Predicted' : 'Excluded'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Clinical Follow-Up Guidance Protocol */}
          {result.clinical_recommendation && (
            <div className="report-section">
              <h4 className="section-title">Recommended Clinical Protocol & Follow-Up</h4>
              <div className="report-recommendation-box">
                <Compass size={18} color="var(--color-teal-primary)" style={{ flexShrink: 0 }} />
                <span>{result.clinical_recommendation}</span>
              </div>
            </div>
          )}

          {/* Signatures & Verification Block */}
          <div className="report-signature-block">
            <div className="sig-column">
              <div className="sig-line" />
              <div className="sig-title">Attending Gynecologic Oncologist</div>
              <div className="sig-sub">M.D. / Clinical Reviewer</div>
            </div>
            <div className="sig-column">
              <div className="sig-line" />
              <div className="sig-title">AI Research Lead (BEC785)</div>
              <div className="sig-sub">Biomedical Engineering & Machine Learning</div>
            </div>
          </div>

          {/* Mandatory Regulatory & Academic Disclaimer */}
          <div className="report-disclaimer">
            <AlertTriangle size={15} style={{ flexShrink: 0 }} />
            <div>
              <strong>Academic Disclaimer (BEC785 Phase 1):</strong> This report is machine-generated by an AI research prototype for academic verification. It is not approved by regulatory medical boards (FDA/EMA/CDSCO) for standalone clinical diagnosis and must be corroborated by a board-certified radiologist/oncologist.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
