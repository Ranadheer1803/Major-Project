import React, { useState, useEffect } from 'react';
import { Layers, Activity, Compass, ShieldCheck, AlertTriangle, AlertOctagon, CheckCircle2, Sliders, ExternalLink } from 'lucide-react';
import { API_BASE_URL } from '../apiConfig';

export default function MultiStageWalkthrough({ onSelectScan }) {
  const [stagesData, setStagesData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [showHeatmaps, setShowHeatmaps] = useState(true);

  useEffect(() => {
    fetch(`${API_BASE_URL}/sample-scans-summary`)
      .then((res) => {
        if (!res.ok) throw new Error('Failed to load sample scans summary');
        return res.json();
      })
      .then((data) => {
        setStagesData(data.stages || []);
        setLoading(false);
      })
      .catch((err) => {
        console.error('Error fetching stage summaries:', err);
        setError(err.message);
        setLoading(false);
      });
  }, []);

  const stageThemes = {
    benign: {
      accent: '#059669',
      bgLight: '#ECFDF5',
      borderLight: '#A7F3D0',
      badgeClass: 'green',
      icon: ShieldCheck,
      headerTitle: 'Stage 0: Benign / Non-Tumorous'
    },
    early_stage: {
      accent: '#2563EB',
      bgLight: '#EFF6FF',
      borderLight: '#BFDBFE',
      badgeClass: 'blue',
      icon: Activity,
      headerTitle: 'Stage I: Early Localized Tumor'
    },
    moderate_stage: {
      accent: '#D97706',
      bgLight: '#FFFBEB',
      borderLight: '#FDE68A',
      badgeClass: 'amber',
      icon: AlertTriangle,
      headerTitle: 'Stage II: Moderate Stage Tumor'
    },
    extreme_stage: {
      accent: '#DC2626',
      bgLight: '#FEF2F2',
      borderLight: '#FCA5A5',
      badgeClass: 'red',
      icon: AlertOctagon,
      headerTitle: 'Stage III/IV: Extreme Invasive Tumor'
    }
  };

  if (loading) {
    return (
      <div className="card loading-card">
        <Activity size={24} className="spin-icon" color="var(--color-teal-primary)" />
        <div style={{ marginTop: '12px', fontWeight: 600 }}>Loading 4-Stage Clinical Ultrasound Matrix...</div>
        <div style={{ fontSize: '13px', color: 'var(--color-text-muted)' }}>
          Extracting acoustic features and Grad-CAM saliency heatmaps across all 4 diagnostic stages
        </div>
      </div>
    );
  }

  if (error || stagesData.length === 0) {
    return (
      <div className="card" style={{ borderLeft: '5px solid var(--color-status-red)' }}>
        <h3 style={{ color: 'var(--color-status-red)', marginBottom: '8px' }}>Unable to Load Stage Comparison</h3>
        <p style={{ fontSize: '14px', color: 'var(--color-text-muted)' }}>
          {error || 'No canonical sample scans were found on the server. Please verify backend service.'}
        </p>
      </div>
    );
  }

  return (
    <div>
      {/* Intro Header Card */}
      <div className="card" style={{ marginBottom: '20px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px' }}>
          <div>
            <h2 className="card-title" style={{ margin: 0 }}>
              <Layers size={20} color="var(--color-teal-primary)" />
              <span>4-Stage Clinical Ultrasound Progression Walkthrough</span>
            </h2>
            <p style={{ fontSize: '14px', color: 'var(--color-text-muted)', marginTop: '4px' }}>
              Comparative acoustic biomarker analysis and AI Grad-CAM localization across the entire O-RADS tumor staging spectrum.
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
            <button
              className={`tool-toggle-btn ${showHeatmaps ? 'active' : ''}`}
              onClick={() => setShowHeatmaps(!showHeatmaps)}
            >
              <Sliders size={14} />
              <span>{showHeatmaps ? 'Showing Grad-CAM Overlay' : 'Showing Raw Ultrasound'}</span>
            </button>
          </div>
        </div>
      </div>

      {/* 4-Stage Synchronized Grid */}
      <div className="multi-stage-grid">
        {stagesData.map((stageItem, idx) => {
          const cls = stageItem.predicted_class || 'benign';
          const theme = stageThemes[cls] || stageThemes.benign;
          const BadgeIcon = theme.icon;
          const displayImg = showHeatmaps && stageItem.gradcam?.overlay_data_url
            ? stageItem.gradcam.overlay_data_url
            : stageItem.original_image_url;

          return (
            <div key={idx} className={`stage-comparison-card ${cls}`}>
              {/* Card Header */}
              <div className="stage-card-header" style={{ borderBottom: `2px solid ${theme.borderLight}` }}>
                <div>
                  <span className="stage-card-badge" style={{ background: theme.bgLight, color: theme.accent, border: `1px solid ${theme.borderLight}` }}>
                    {stageItem.tumor_stage || `Stage ${idx}`}
                  </span>
                  <div className="stage-card-title" style={{ color: theme.accent }}>
                    {theme.headerTitle.split(':')[1]}
                  </div>
                </div>

                <div className="stage-card-score" style={{ color: theme.accent }}>
                  <span className="score-num">{stageItem.staging_score}</span>
                  <span className="score-den">/100</span>
                </div>
              </div>

              {/* Ultrasound / Heatmap Image Display */}
              <div className="stage-img-wrap">
                <img
                  src={displayImg}
                  alt={stageItem.stage_title}
                  className="stage-card-scan"
                />
                <div className="stage-img-tag" style={{ background: theme.accent }}>
                  {showHeatmaps ? 'Grad-CAM Saliency' : 'B-Mode Ultrasound'}
                </div>
              </div>

              {/* O-RADS Risk Strip */}
              <div className="stage-orads-strip" style={{ background: theme.bgLight, color: theme.accent }}>
                <BadgeIcon size={14} />
                <span>{stageItem.orads_category || stageItem.risk_level}</span>
              </div>

              {/* Clinical Features List */}
              <div className="stage-features-container">
                <div style={{ fontSize: '11px', fontWeight: 700, color: 'var(--color-text-muted)', textTransform: 'uppercase', marginBottom: '6px' }}>
                  Acoustic Biomarkers
                </div>
                {(stageItem.clinical_features || []).slice(0, 3).map((feat, fIdx) => (
                  <div key={fIdx} className="stage-feature-bullet">
                    <CheckCircle2 size={12} color={theme.accent} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>{feat}</span>
                  </div>
                ))}
              </div>

              {/* Action Button */}
              {onSelectScan && (
                <div className="stage-card-footer">
                  <button
                    className="btn-secondary"
                    style={{ width: '100%', justifyContent: 'center', fontSize: '12px', padding: '6px 12px' }}
                    onClick={() => onSelectScan(stageItem)}
                  >
                    <ExternalLink size={14} />
                    <span>Open in Full Visualizer</span>
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
