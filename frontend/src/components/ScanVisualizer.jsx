import React, { useState } from 'react';
import { Eye, Layers, Compass, Sliders, Crosshair, ZoomIn, RefreshCw, FileText } from 'lucide-react';

export default function ScanVisualizer({ result, onOpenReport }) {
  const [viewMode, setViewMode] = useState('overlay'); // 'overlay', 'sideBySide', 'original', 'heatmap'
  const [opacity, setOpacity] = useState(65);
  const [invertBmode, setInvertBmode] = useState(false);
  const [showRoiBox, setShowRoiBox] = useState(true);
  const [contrastBoost, setContrastBoost] = useState(false);

  if (!result) return null;

  const originalImg = result.original_image_url || result.previewUrl;
  const gradcam = result.gradcam;
  const hasGradcam = !!(gradcam && gradcam.heatmap_data_url);

  // Compute CSS filter for ultrasound image
  const imgFilter = `${invertBmode ? 'invert(1) ' : ''}${contrastBoost ? 'contrast(1.35) brightness(1.05)' : ''}`.trim() || 'none';

  return (
    <div className="scan-visualizer-container">
      {/* Visualizer Top Bar */}
      <div className="scan-visualizer-header">
        <div className="visualizer-title-wrap">
          <Eye size={17} color="var(--color-teal-primary)" />
          <span className="visualizer-title">Ultrasound Acoustic & Grad-CAM Lesion Visualizer</span>
          {result.orads_category && (
            <span className="orads-badge">{result.orads_category}</span>
          )}
        </div>

        {/* View Mode Segmented Switch */}
        <div className="view-mode-tabs">
          <button
            className={`view-mode-btn ${viewMode === 'overlay' ? 'active' : ''}`}
            onClick={() => setViewMode('overlay')}
          >
            Overlay
          </button>
          <button
            className={`view-mode-btn ${viewMode === 'sideBySide' ? 'active' : ''}`}
            onClick={() => setViewMode('sideBySide')}
          >
            Side-by-Side
          </button>
          <button
            className={`view-mode-btn ${viewMode === 'original' ? 'active' : ''}`}
            onClick={() => setViewMode('original')}
          >
            Ultrasound Only
          </button>
          {hasGradcam && (
            <button
              className={`view-mode-btn ${viewMode === 'heatmap' ? 'active' : ''}`}
              onClick={() => setViewMode('heatmap')}
            >
              Heatmap Only
            </button>
          )}
        </div>
      </div>

      {/* Main Image Display Area */}
      <div className="scan-display-area">
        {viewMode === 'sideBySide' ? (
          /* Side by Side Mode */
          <div className="side-by-side-grid">
            <div className="scan-frame">
              <div className="scan-frame-tag">B-Mode Ultrasound Scan</div>
              <img
                src={originalImg}
                alt="Ultrasound Original"
                className="scan-img"
                style={{ filter: imgFilter }}
              />
            </div>
            <div className="scan-frame">
              <div className="scan-frame-tag heatmap-tag">Grad-CAM Lesion Hotspot</div>
              {hasGradcam ? (
                <img
                  src={gradcam.heatmap_data_url}
                  alt="Grad-CAM Saliency Heatmap"
                  className="scan-img"
                />
              ) : (
                <div className="no-gradcam-placeholder">Heatmap not available</div>
              )}
            </div>
          </div>
        ) : (
          /* Single / Overlay View Mode */
          <div className="scan-single-frame">
            {/* Base Ultrasound Image */}
            {viewMode !== 'heatmap' && originalImg && (
              <img
                src={originalImg}
                alt="Ultrasound Base"
                className="scan-img base-layer"
                style={{ filter: imgFilter }}
              />
            )}

            {/* Heatmap Overlay Layer with Dynamic Alpha */}
            {hasGradcam && (viewMode === 'overlay' || viewMode === 'heatmap') && (
              <img
                src={gradcam.heatmap_data_url}
                alt="Grad-CAM Overlay"
                className="scan-img overlay-layer"
                style={{
                  opacity: viewMode === 'heatmap' ? 1.0 : opacity / 100,
                  mixBlendMode: viewMode === 'heatmap' ? 'normal' : 'screen'
                }}
              />
            )}

            {/* ROI Bounding Box & Centroid Crosshair */}
            {showRoiBox && gradcam?.roi && viewMode !== 'heatmap' && (
              <div
                className="roi-bounding-box"
                style={{
                  left: `${(gradcam.roi.x / (result.original_resolution?.[0] || 320)) * 100}%`,
                  top: `${(gradcam.roi.y / (result.original_resolution?.[1] || 320)) * 100}%`,
                  width: `${(gradcam.roi.width / (result.original_resolution?.[0] || 320)) * 100}%`,
                  height: `${(gradcam.roi.height / (result.original_resolution?.[1] || 320)) * 100}%`
                }}
              >
                <span className="roi-label">
                  ROI: {gradcam.roi.area_percentage}% Area
                </span>
                <div className="roi-crosshair" />
              </div>
            )}
          </div>
        )}
      </div>

      {/* Interactive Controls Toolbar */}
      <div className="scan-controls-toolbar">
        {/* Heatmap Opacity Slider (Only in overlay mode) */}
        {viewMode === 'overlay' && hasGradcam && (
          <div className="control-group">
            <span className="control-label">Heatmap Opacity: {opacity}%</span>
            <input
              type="range"
              min="10"
              max="100"
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              className="opacity-slider"
            />
          </div>
        )}

        {/* Toggles */}
        <div className="control-actions">
          {hasGradcam && (
            <button
              className={`tool-toggle-btn ${showRoiBox ? 'active' : ''}`}
              onClick={() => setShowRoiBox(!showRoiBox)}
              title="Toggle estimated lesion Region of Interest"
            >
              <Crosshair size={14} />
              <span>Lesion ROI Box</span>
            </button>
          )}

          <button
            className={`tool-toggle-btn ${invertBmode ? 'active' : ''}`}
            onClick={() => setInvertBmode(!invertBmode)}
            title="Invert B-mode grayscale intensities"
          >
            <RefreshCw size={14} />
            <span>Invert B-Mode</span>
          </button>

          <button
            className={`tool-toggle-btn ${contrastBoost ? 'active' : ''}`}
            onClick={() => setContrastBoost(!contrastBoost)}
            title="Boost acoustic edge contrast"
          >
            <Sliders size={14} />
            <span>Acoustic Contrast</span>
          </button>

          {onOpenReport && (
            <button
              className="report-export-trigger-btn"
              onClick={onOpenReport}
              title="Generate and print standardized clinical report"
            >
              <FileText size={15} />
              <span>Print Clinical Report</span>
            </button>
          )}
        </div>
      </div>

      {/* Quantitative Biomarker & ROI Telemetry */}
      {gradcam?.roi && (
        <div className="roi-telemetry-strip">
          <div className="telemetry-item">
            <span className="telemetry-label">Lesion Dimensions</span>
            <span className="telemetry-value">
              {gradcam.roi.width} × {gradcam.roi.height} px
            </span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Field Area Share</span>
            <span className="telemetry-value">{gradcam.roi.area_percentage}% of field</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Centroid Focus</span>
            <span className="telemetry-value">
              [{gradcam.roi.centroid[0]}, {gradcam.roi.centroid[1]}]
            </span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Peak Activation</span>
            <span className="telemetry-value">
              {gradcam.peak_activation_score} (Hotspot)
            </span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">O-RADS Rating</span>
            <span className="telemetry-value highlight">
              {result.orads_category ? result.orads_category.split(' ')[0] : 'O-RADS'}
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
