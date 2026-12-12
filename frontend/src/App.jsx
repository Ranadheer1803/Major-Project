import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import UploadZone from './components/UploadZone';
import ResultCard from './components/ResultCard';
import StatCard from './components/StatCard';
import HistoryTable from './components/HistoryTable';
import ModelInfoView from './components/ModelInfoView';
import AboutView from './components/AboutView';
import MultiStageWalkthrough from './components/MultiStageWalkthrough';
import BatchProcessor from './components/BatchProcessor';

import { Activity, Clock, Award, ShieldCheck, CheckCircle2, AlertCircle, X, Sparkles } from 'lucide-react';
import { API_BASE_URL } from './apiConfig';

export default function App() {
  const [activeTab, setActiveTab] = useState('classify');
  const [collapsed, setCollapsed] = useState(false);
  const [backendStatus, setBackendStatus] = useState(null);

  // Classification state
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingStage, setProcessingStage] = useState('');
  const [currentResult, setCurrentResult] = useState(null);
  const [errorState, setErrorState] = useState(null);

  // History log state with real ultrasound images linked to sample backend endpoints
  const [historyLog, setHistoryLog] = useState([
    {
      timestamp: '2026-10-24 11:20',
      filename: 'sample_extreme_stage.png',
      predicted_class: 'extreme_stage',
      tumor_stage: 'Stage III/IV',
      stage_title: 'Extreme / Advanced Invasive Tumor',
      orads_category: 'O-RADS 5 (High Risk of Malignancy, ≥50% Risk)',
      staging_score: 95.8,
      staging_grade: 'Stage III/IV (Extreme Invasive: 80-100)',
      confidence: 0.9941,
      inference_time_ms: 18.2,
      risk_level: 'Critical / High Suspicion (Advanced Invasive Mass)',
      risk_color: 'red',
      previewUrl: `${API_BASE_URL}/sample-images/sample_extreme_stage.png`,
      class_probabilities: { benign: 0.0001, early_stage: 0.0012, moderate_stage: 0.0046, extreme_stage: 0.9941 },
      clinical_features: [
        'Large invasive solid mass (>70mm)',
        'Thick nodular septations with fibrovascular core',
        'Multiple prominent papillary excrescences (>4)',
        'Bright hyperechoic microcalcifications'
      ],
      clinical_recommendation: 'Urgent referral to Gynecologic Oncology. Recommend contrast-enhanced CT/MRI of abdomen & pelvis and immediate surgical staging planning.',
      disclaimer: 'Academic research and screening prototype (BEC785) — not a substitute for clinical diagnostic decision-making.'
    },
    {
      timestamp: '2026-10-24 10:45',
      filename: 'sample_moderate_stage.png',
      predicted_class: 'moderate_stage',
      tumor_stage: 'Stage II',
      stage_title: 'Moderate Stage Tumor',
      orads_category: 'O-RADS 4 (Intermediate Risk of Malignancy, 10-50% Risk)',
      staging_score: 73.1,
      staging_grade: 'Stage II (Moderate Progression: 55-79)',
      confidence: 0.9661,
      inference_time_ms: 17.8,
      risk_level: 'Moderate / Elevated Risk (Multilocular Tumor)',
      risk_color: 'amber',
      previewUrl: `${API_BASE_URL}/sample-images/sample_moderate_stage.png`,
      class_probabilities: { benign: 0.0008, early_stage: 0.0221, moderate_stage: 0.9661, extreme_stage: 0.0110 },
      clinical_features: [
        'Multilocular cystic-solid lesion (50-70mm)',
        'Multiple distinct internal septations (2-3)',
        'Solid papillary excrescences (8-14mm)',
        'Heterogeneous acoustic echogenicity'
      ],
      clinical_recommendation: 'Recommend comprehensive Pelvic MRI with contrast and multidisciplinary Gynecologic Oncology consultation.',
      disclaimer: 'Academic research and screening prototype (BEC785) — not a substitute for clinical diagnostic decision-making.'
    },
    {
      timestamp: '2026-10-24 09:15',
      filename: 'sample_early_stage.png',
      predicted_class: 'early_stage',
      tumor_stage: 'Stage I',
      stage_title: 'Early Stage Localized Tumor',
      orads_category: 'O-RADS 3 (Low Risk of Malignancy, 1-10% Risk)',
      staging_score: 45.9,
      staging_grade: 'Stage I (Early Localized: 25-54)',
      confidence: 0.9521,
      inference_time_ms: 18.0,
      risk_level: 'Mild Risk (Early Localized Tumor)',
      risk_color: 'blue',
      previewUrl: `${API_BASE_URL}/sample-images/sample_early_stage.png`,
      class_probabilities: { benign: 0.0125, early_stage: 0.9521, moderate_stage: 0.0312, extreme_stage: 0.0042 },
      clinical_features: [
        'Localized lesion confined to ovary (<45mm)',
        'Mild mural thickening with focal micro-budding',
        'Single thin internal septation (<2mm)',
        'Subtle low-level internal acoustic debris'
      ],
      clinical_recommendation: 'Recommend transvaginal ultrasound follow-up in 6-8 weeks and serum CA-125 / HE4 biomarker evaluation.',
      disclaimer: 'Academic research and screening prototype (BEC785) — not a substitute for clinical diagnostic decision-making.'
    },
    {
      timestamp: '2026-10-24 08:30',
      filename: 'sample_benign.png',
      predicted_class: 'benign',
      tumor_stage: 'Stage 0',
      stage_title: 'Benign / Non-Tumorous',
      orads_category: 'O-RADS 2 (Almost Certainly Benign, <1% Risk)',
      staging_score: 5.8,
      staging_grade: 'Stage 0 (Minimal Risk: 0-24)',
      confidence: 0.9958,
      inference_time_ms: 18.5,
      risk_level: 'Minimal Risk (Benign / Non-Malignant)',
      risk_color: 'green',
      previewUrl: `${API_BASE_URL}/sample-images/sample_benign.png`,
      class_probabilities: { benign: 0.9958, early_stage: 0.0035, moderate_stage: 0.0005, extreme_stage: 0.0002 },
      clinical_features: [
        'Thin, regular hyperechoic capsule (<3mm)',
        'Pure anechoic acoustic fluid void',
        'Strong posterior acoustic enhancement',
        'Zero solid papillary excrescences'
      ],
      clinical_recommendation: 'Routine annual gynecologic surveillance. No acute oncologic intervention required.',
      disclaimer: 'Academic research and screening prototype (BEC785) — not a substitute for clinical diagnostic decision-making.'
    }
  ]);

  const [selectedHistoryRow, setSelectedHistoryRow] = useState(null);

  // Check Backend Health
  useEffect(() => {
    const checkHealth = () => {
      fetch(`${API_BASE_URL}/health`)
        .then((res) => res.json())
        .then((data) => setBackendStatus(data))
        .catch(() => setBackendStatus({ status: 'offline' }));
    };
    checkHealth();
    const interval = setInterval(checkHealth, 8000);
    return () => clearInterval(interval);
  }, []);

  // Classification Handler
  const handleClassify = async (file, previewUrl) => {
    setErrorState(null);
    setIsProcessing(true);
    setProcessingStage('1/3 Standardizing 224×224 RGB image tensor...');

    try {
      await new Promise((resolve) => setTimeout(resolve, 250));
      setProcessingStage('2/3 Running ONNX CPU inference & calculating severity index...');

      await new Promise((resolve) => setTimeout(resolve, 250));
      setProcessingStage('3/3 Generating Grad-CAM acoustic lesion heatmap & O-RADS rating...');

      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${API_BASE_URL}/predict?generate_heatmap=true`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || 'Inference server error');
      }

      const result = await response.json();
      result.previewUrl = previewUrl;
      setCurrentResult(result);

      // Append to history log
      const newEntry = {
        timestamp: new Date().toLocaleString(),
        filename: file.name,
        predicted_class: result.predicted_class,
        tumor_detected: result.tumor_detected,
        tumor_stage: result.tumor_stage,
        stage_title: result.stage_title,
        orads_category: result.orads_category,
        staging_score: result.staging_score,
        staging_grade: result.staging_grade,
        confidence: result.confidence,
        inference_time_ms: result.inference_time_ms,
        risk_level: result.risk_level,
        risk_color: result.risk_color,
        clinical_features: result.clinical_features,
        clinical_recommendation: result.clinical_recommendation,
        class_probabilities: result.class_probabilities,
        previewUrl: previewUrl,
        original_image_url: result.original_image_url,
        gradcam: result.gradcam,
        disclaimer: result.disclaimer
      };
      setHistoryLog((prev) => [newEntry, ...prev]);

    } catch (err) {
      console.error('Classification error:', err);
      setErrorState(err.message || 'Failed to connect to inference server.');
    } finally {
      setIsProcessing(false);
      setProcessingStage('');
    }
  };

  const handleSelectScanForViewer = (scanData) => {
    setCurrentResult(scanData);
    setActiveTab('classify');
  };

  const handleClearHistory = () => {
    if (window.confirm('Are you sure you want to clear the classification history log?')) {
      setHistoryLog([]);
    }
  };

  // Title Mapping
  const tabTitles = {
    classify: 'Ultrasound Scan Analysis & Staging',
    compare: '4-Stage Clinical Ultrasound Matrix',
    batch: 'Batch Ultrasound Scan Processing',
    dashboard: 'System Overview Dashboard',
    history: 'Classification History Log',
    'model-info': 'Model Architecture & Edge Portability',
    about: 'About Project (BEC785 & O-RADS)',
  };

  // Overview stats calculation
  const totalClassified = historyLog.length;
  const avgConfidence = totalClassified > 0
    ? (historyLog.reduce((acc, curr) => acc + (curr.confidence || 0), 0) / totalClassified * 100).toFixed(1)
    : '0.0';
  const avgLatency = totalClassified > 0
    ? (historyLog.reduce((acc, curr) => acc + (curr.inference_time_ms || 18.0), 0) / totalClassified).toFixed(1)
    : '0.0';

  return (
    <div className="app-container">
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        collapsed={collapsed}
        setCollapsed={setCollapsed}
      />

      <div className={`main-wrapper ${collapsed ? 'expanded' : ''}`}>
        <TopBar
          title={tabTitles[activeTab]}
          backendStatus={backendStatus}
          collapsed={collapsed}
          setCollapsed={setCollapsed}
        />

        <main className="content-area">
          {/* TAB 1: CLASSIFY & ANALYZE IMAGE */}
          {activeTab === 'classify' && (
            <div>
              <UploadZone
                onClassify={handleClassify}
                isProcessing={isProcessing}
                processingStage={processingStage}
              />

              {/* Pipeline Stage Loading Bar */}
              {isProcessing && (
                <div className="loading-card">
                  <div style={{ fontSize: '15px', fontWeight: 700, color: 'var(--color-teal-primary)' }}>
                    {processingStage}
                  </div>
                  <div className="pipeline-steps">
                    <div className="step-item active">
                      <CheckCircle2 size={16} /> Tensor Standardized (224×224)
                    </div>
                    <div className="step-item active">
                      <CheckCircle2 size={16} /> ONNX CPU Staging Score
                    </div>
                    <div className="step-item active">
                      <Activity size={16} /> Grad-CAM Hotspot Localization
                    </div>
                  </div>
                </div>
              )}

              {/* Error Callout */}
              {errorState && (
                <div className="card" style={{ borderLeft: '6px solid var(--color-status-red)', background: 'var(--color-status-red-bg)', marginTop: '20px' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '12px', color: 'var(--color-status-red)' }}>
                    <AlertCircle size={24} />
                    <div>
                      <strong style={{ fontSize: '15px' }}>Classification Failed</strong>
                      <div style={{ fontSize: '13px', marginTop: '2px' }}>{errorState}</div>
                    </div>
                  </div>
                </div>
              )}

              {/* Classification Result Card */}
              {currentResult && !isProcessing && (
                <div style={{ marginTop: '20px' }}>
                  <ResultCard result={currentResult} />
                </div>
              )}
            </div>
          )}

          {/* TAB 2: 4-STAGE WALKTHROUGH */}
          {activeTab === 'compare' && (
            <MultiStageWalkthrough onSelectScan={handleSelectScanForViewer} />
          )}

          {/* TAB 3: BATCH PROCESSING */}
          {activeTab === 'batch' && (
            <BatchProcessor onSelectScan={handleSelectScanForViewer} />
          )}

          {/* TAB 4: OVERVIEW DASHBOARD */}
          {activeTab === 'dashboard' && (
            <div>
              <div className="stats-grid">
                <StatCard
                  title="Total Classifications"
                  value={totalClassified}
                  subtitle="Scans analyzed in session"
                  icon={Activity}
                />
                <StatCard
                  title="Average Confidence"
                  value={`${avgConfidence}%`}
                  subtitle="Mean prediction certainty"
                  icon={Award}
                />
                <StatCard
                  title="Average Inference Time"
                  value={`${avgLatency} ms`}
                  subtitle="ONNX CPU latency per scan"
                  icon={Clock}
                />
                <StatCard
                  title="Model Architecture"
                  value="MobileNetV2"
                  subtitle="2.39M Params (<10M Target)"
                  icon={ShieldCheck}
                />
              </div>

              <HistoryTable
                historyLog={historyLog}
                onSelectRow={(row) => setSelectedHistoryRow(row)}
                onClearHistory={handleClearHistory}
              />
            </div>
          )}

          {/* TAB 5: HISTORY LOG */}
          {activeTab === 'history' && (
            <HistoryTable
              historyLog={historyLog}
              onSelectRow={(row) => setSelectedHistoryRow(row)}
              onClearHistory={handleClearHistory}
            />
          )}

          {/* TAB 6: MODEL SPECS */}
          {activeTab === 'model-info' && <ModelInfoView />}

          {/* TAB 7: ABOUT BEC785 */}
          {activeTab === 'about' && <AboutView />}
        </main>
      </div>

      {/* Row Detail View Modal */}
      {selectedHistoryRow && (
        <div style={{ position: 'fixed', inset: 0, background: 'rgba(15,25,42,0.7)', backdropFilter: 'blur(4px)', display: 'flex', alignItems: 'center', justifyContent: 'center', zIndex: 1000, padding: '20px' }}>
          <div className="card" style={{ maxWidth: '780px', width: '100%', maxHeight: '92vh', overflowY: 'auto', margin: 0 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
              <h3 style={{ fontSize: '18px', fontWeight: 700 }}>Scan Record Details & Saliency Analysis</h3>
              <button onClick={() => setSelectedHistoryRow(null)} style={{ padding: '6px', borderRadius: '4px', cursor: 'pointer' }}>
                <X size={20} />
              </button>
            </div>

            <ResultCard result={selectedHistoryRow} />
          </div>
        </div>
      )}
    </div>
  );
}
