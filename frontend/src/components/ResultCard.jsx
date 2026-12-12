import React, { useState } from 'react';
import { Activity, Clock, ShieldCheck, AlertTriangle, Layers, Cpu, Compass, CheckCircle2, AlertOctagon, FileText, Download } from 'lucide-react';
import ScanVisualizer from './ScanVisualizer';
import ReportModal from './ReportModal';

export default function ResultCard({ result }) {
  const [showReportModal, setShowReportModal] = useState(false);

  if (!result) return null;

  const cls = result.predicted_class || 'benign';
  const confidencePct = (result.confidence * 100).toFixed(1);
  const stagingScore = typeof result.staging_score === 'number' ? result.staging_score : 0;

  // Staging visual palette
  const stageThemes = {
    benign: {
      accentClass: 'benign',
      badgeClass: 'green',
      color: '#059669',
      bgLight: '#ECFDF5',
      borderLight: '#A7F3D0',
      icon: ShieldCheck,
      stageLabel: 'Stage 0',
      title: result.stage_title || 'Benign / Non-Tumorous'
    },
    early_stage: {
      accentClass: 'early',
      badgeClass: 'blue',
      color: '#2563EB',
      bgLight: '#EFF6FF',
      borderLight: '#BFDBFE',
      icon: Activity,
      stageLabel: 'Stage I',
      title: result.stage_title || 'Early Stage Localized Tumor'
    },
    moderate_stage: {
      accentClass: 'moderate',
      badgeClass: 'amber',
      color: '#D97706',
      bgLight: '#FFFBEB',
      borderLight: '#FDE68A',
      icon: AlertTriangle,
      stageLabel: 'Stage II',
      title: result.stage_title || 'Moderate Stage Tumor'
    },
    extreme_stage: {
      accentClass: 'extreme',
      badgeClass: 'red',
      color: '#DC2626',
      bgLight: '#FEF2F2',
      borderLight: '#FCA5A5',
      icon: AlertOctagon,
      stageLabel: 'Stage III/IV',
      title: result.stage_title || 'Extreme / Advanced Invasive Tumor'
    }
  };

  const theme = stageThemes[cls] || stageThemes.benign;
  const BadgeIcon = theme.icon;

  // Class label map for distribution
  const displayNames = {
    benign: 'Benign (Stage 0)',
    early_stage: 'Early Stage (Stage I)',
    moderate_stage: 'Moderate Stage (Stage II)',
    extreme_stage: 'Extreme Stage (Stage III/IV)'
  };

  const barColors = {
    benign: '#10B981',
    early_stage: '#3B82F6',
    moderate_stage: '#F59E0B',
    extreme_stage: '#EF4444'
  };

  // Safe pointer position clamped to [2, 98]%
  const needlePos = Math.max(2, Math.min(98, stagingScore));

  return (
    <div className={`card result-card ${theme.accentClass}`}>
      {/* Header Bar */}
      <div className="result-header">
        <div>
          <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--color-text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
            Diagnostic Staging Assessment
          </div>
          <div className="predicted-label" style={{ color: theme.color, marginTop: '2px' }}>
            {theme.title}
          </div>
          <div style={{ display: 'flex', gap: '8px', alignItems: 'center', marginTop: '6px', flexWrap: 'wrap' }}>
            <span
              className="stage-pill"
              style={{
                background: theme.bgLight,
                color: theme.color,
                border: `1px solid ${theme.borderLight}`
              }}
            >
              {theme.stageLabel}
            </span>
            <span style={{ fontSize: '13px', color: 'var(--color-text-muted)' }}>
              Confidence: <strong>{confidencePct}%</strong>
            </span>
            {result.orads_category && (
              <span className="orads-badge">{result.orads_category}</span>
            )}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '8px' }}>
          <div className={`risk-badge ${theme.badgeClass}`}>
            <BadgeIcon size={16} />
            <span>{result.risk_level}</span>
          </div>

          <button
            className="btn-primary"
            style={{ padding: '6px 14px', fontSize: '13px' }}
            onClick={() => setShowReportModal(true)}
          >
            <FileText size={15} />
            <span>Print Clinical Report</span>
          </button>
        </div>
      </div>

      {/* FEATURE: Interactive Ultrasound & Grad-CAM Visualizer */}
      <ScanVisualizer
        result={result}
        onOpenReport={() => setShowReportModal(true)}
      />

      {/* Hero Section: Tumor Staging Severity Score */}
      <div className="staging-score-hero" style={{ marginTop: '20px' }}>
        <div className="staging-score-header">
          <div>
            <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--color-text-muted)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
              Tumor Staging Severity Index
            </div>
            <div className="staging-score-val-wrap">
              <span className="staging-score-number" style={{ color: theme.color }}>
                {stagingScore}
              </span>
              <span className="staging-score-scale">/ 100</span>
            </div>
          </div>

          <div
            className="staging-grade-badge"
            style={{
              background: theme.bgLight,
              color: theme.color,
              border: `1px solid ${theme.borderLight}`
            }}
          >
            <Compass size={15} />
            <span>{result.staging_grade || `${theme.stageLabel} Staging Assessment`}</span>
          </div>
        </div>

        {/* Visual Staging Severity Meter */}
        <div className="staging-track-wrapper">
          <div className="staging-track">
            <div className="track-segment seg-benign" title="Stage 0: Benign (0 - 24)" />
            <div className="track-segment seg-early" title="Stage I: Early Localized (25 - 54)" />
            <div className="track-segment seg-moderate" title="Stage II: Moderate Progression (55 - 79)" />
            <div className="track-segment seg-extreme" title="Stage III/IV: Extreme Invasive (80 - 100)" />
          </div>

          {/* Needle / Indicator Marker */}
          <div style={{ position: 'relative', width: '100%', height: '20px' }}>
            <div
              style={{
                position: 'absolute',
                left: `${needlePos}%`,
                top: '0px',
                transform: 'translateX(-50%)',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                transition: 'left 0.5s ease-out'
              }}
            >
              <div
                style={{
                  width: 0,
                  height: 0,
                  borderLeft: '5px solid transparent',
                  borderRight: '5px solid transparent',
                  borderBottom: `6px solid ${theme.color}`
                }}
              />
              <div
                style={{
                  fontSize: '11px',
                  fontWeight: 800,
                  color: theme.color,
                  marginTop: '1px',
                  whiteSpace: 'nowrap'
                }}
              >
                Score {stagingScore}
              </div>
            </div>
          </div>

          {/* Staging Milestones Guide */}
          <div className="staging-milestones">
            <div className="milestone-item" style={{ color: '#059669' }}>
              <span style={{ fontWeight: 700 }}>Stage 0: Benign</span>
              <span style={{ fontSize: '10px' }}>0 – 24 (Minimal)</span>
            </div>
            <div className="milestone-item" style={{ color: '#2563EB' }}>
              <span style={{ fontWeight: 700 }}>Stage I: Early</span>
              <span style={{ fontSize: '10px' }}>25 – 54 (Mild)</span>
            </div>
            <div className="milestone-item" style={{ color: '#D97706' }}>
              <span style={{ fontWeight: 700 }}>Stage II: Moderate</span>
              <span style={{ fontSize: '10px' }}>55 – 79 (Elevated)</span>
            </div>
            <div className="milestone-item" style={{ color: '#DC2626' }}>
              <span style={{ fontWeight: 700 }}>Stage III/IV: Extreme</span>
              <span style={{ fontSize: '10px' }}>80 – 100 (Critical)</span>
            </div>
          </div>
        </div>
      </div>

      {/* Grid: Confidence Gauge & 4-Class Probability Distribution */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: '20px', marginTop: '20px' }}>
        {/* Circular Gauge */}
        <div className="gauge-container" style={{ margin: 0 }}>
          <div
            className="gauge-circle"
            style={{
              '--gauge-color': theme.color,
              '--gauge-percent': `${confidencePct}%`
            }}
          >
            <div className="gauge-inner">
              <span className="gauge-value" style={{ color: theme.color, fontSize: '20px', fontWeight: 800 }}>
                {confidencePct}%
              </span>
              <span className="gauge-label" style={{ fontSize: '11px' }}>Confidence</span>
            </div>
          </div>

          <div>
            <div style={{ fontSize: '14px', fontWeight: 700, color: 'var(--color-text-main)' }}>
              Model Prediction Certainty
            </div>
            <div style={{ fontSize: '13px', color: 'var(--color-text-muted)', marginTop: '4px' }}>
              Assigned highest probability to <strong>{theme.title}</strong> ({confidencePct}%).
            </div>
          </div>
        </div>

        {/* 4-Class Probability Breakdown */}
        <div style={{ background: '#F8FAFC', padding: '16px', borderRadius: 'var(--radius-md)', border: '1px solid var(--color-border-subtle)' }}>
          <div style={{ fontSize: '12px', fontWeight: 700, color: 'var(--color-text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '12px' }}>
            Multi-Stage Probability Distribution
          </div>

          {Object.entries(result.class_probabilities || {}).map(([stageKey, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const isTop = stageKey === result.predicted_class;
            const barColor = barColors[stageKey] || '#64748B';
            return (
              <div key={stageKey} style={{ marginBottom: '8px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', fontWeight: isTop ? 700 : 500 }}>
                  <span style={{ color: isTop ? theme.color : 'var(--color-text-main)' }}>
                    {displayNames[stageKey] || stageKey}
                  </span>
                  <span>{pct}%</span>
                </div>
                <div style={{ height: '7px', background: '#E2E8F0', borderRadius: '4px', overflow: 'hidden', marginTop: '3px' }}>
                  <div
                    style={{
                      height: '100%',
                      width: `${pct}%`,
                      background: barColor,
                      transition: 'width 0.4s ease'
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Ultrasound Acoustic Features */}
      {result.clinical_features && result.clinical_features.length > 0 && (
        <div style={{ marginTop: '20px' }}>
          <div style={{ fontSize: '13px', fontWeight: 700, color: 'var(--color-text-main)', marginBottom: '8px' }}>
            Key Ultrasound Acoustic Biomarkers
          </div>
          <div className="clinical-features-grid">
            {result.clinical_features.map((feature, idx) => (
              <div key={idx} className="clinical-feature-chip">
                <CheckCircle2 size={14} color={theme.color} style={{ flexShrink: 0 }} />
                <span>{feature}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Clinical Guidance / Recommendation Callout */}
      {result.clinical_recommendation && (
        <div
          className={`clinical-rec-box ${
            cls === 'extreme_stage' ? 'high-risk' : cls === 'moderate_stage' ? 'moderate-risk' : cls === 'early_stage' ? 'early-risk' : ''
          }`}
          style={{ marginTop: '20px' }}
        >
          <Compass size={20} color={theme.color} style={{ flexShrink: 0, marginTop: '2px' }} />
          <div>
            <div style={{ fontSize: '13px', fontWeight: 700, color: theme.color, marginBottom: '2px' }}>
              Clinical Follow-Up Guidance ({theme.stageLabel})
            </div>
            <div style={{ fontSize: '13px', color: 'var(--color-text-main)', lineHeight: 1.5 }}>
              {result.clinical_recommendation}
            </div>
          </div>
        </div>
      )}

      {/* Latency & Tensor Metadata Bar */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '20px', marginTop: '20px', paddingTop: '16px', borderTop: '1px solid var(--color-border-subtle)', fontSize: '13px', color: 'var(--color-text-muted)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Clock size={16} color="var(--color-accent-mint)" />
          <span>Inference Time: <strong>{result.inference_time_ms} ms</strong></span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Layers size={16} color="var(--color-accent-mint)" />
          <span>Input Shape: <code>[1, 3, 224, 224]</code></span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Cpu size={16} color="var(--color-accent-mint)" />
          <span>Engine: <strong>{result.inference_backend || 'ONNXRuntime CPU'}</strong></span>
        </div>
      </div>

      {/* ESP32 Edge Triage Co-Processor Telemetry */}
      {result.esp32_edge && (
        <div
          style={{
            marginTop: '12px',
            padding: '10px 14px',
            borderRadius: 'var(--radius-md)',
            border: result.esp32_edge.esp32_connected ? '1px solid #A7F3D0' : '1px solid var(--color-border-subtle)',
            background: result.esp32_edge.esp32_connected ? '#ECFDF5' : '#F8FAFC',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: '10px',
            fontSize: '12px',
            color: 'var(--color-text-main)'
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Cpu size={15} color={result.esp32_edge.esp32_connected ? '#059669' : '#64748B'} />
            <span>
              <strong>ESP32 Edge Co-Processor:</strong>{' '}
              {result.esp32_edge.esp32_connected
                ? `Connected (${result.esp32_edge.port})`
                : `Standby (${result.esp32_edge.reason || 'Not connected — local scoring active'})`}
            </span>
          </div>
          {result.esp32_edge.esp32_connected && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '14px', color: '#065F46' }}>
              <span>ESP32 Score: <strong>{result.esp32_edge.staging_score}</strong></span>
              <span>Stage: <strong>{result.esp32_edge.tumor_stage}</strong></span>
              <span>Alert Level: <strong>{result.esp32_edge.alert_level}</strong></span>
              <span>Compute: <strong>{result.esp32_edge.esp32_compute_us} µs</strong></span>
            </div>
          )}
        </div>
      )}

      {/* Disclaimer Callout Banner */}
      <div className="disclaimer-banner" style={{ marginTop: '16px' }}>
        <AlertTriangle size={18} style={{ flexShrink: 0 }} />
        <div>
          <strong>Screening Prototype Only:</strong> {result.disclaimer}
        </div>
      </div>

      {/* Clinical Report Printable Modal */}
      {showReportModal && (
        <ReportModal
          result={result}
          onClose={() => setShowReportModal(false)}
        />
      )}
    </div>
  );
}
