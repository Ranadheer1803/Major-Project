import React, { useState, useRef } from 'react';
import { UploadCloud, FileSpreadsheet, Download, CheckCircle2, AlertCircle, Clock, Activity, Eye, Trash2 } from 'lucide-react';
import { API_BASE_URL } from '../apiConfig';

export default function BatchProcessor({ onSelectScan }) {
  const fileInputRef = useRef(null);
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [batchResults, setBatchResults] = useState(null);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  const handleFiles = (files) => {
    const valid = Array.from(files).filter(f => f.type.startsWith('image/'));
    if (valid.length === 0) {
      alert('Please select valid image files (PNG, JPG, JPEG, BMP).');
      return;
    }
    if (valid.length > 25) {
      alert('Maximum 25 images per batch. Trimming to first 25.');
      setSelectedFiles(valid.slice(0, 25));
    } else {
      setSelectedFiles(valid);
    }
    setBatchResults(null);
    setError(null);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files) {
      handleFiles(e.dataTransfer.files);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setDragActive(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setDragActive(false);
  };

  const runBatchInference = async () => {
    if (selectedFiles.length === 0) return;
    setIsProcessing(true);
    setError(null);

    try {
      const formData = new FormData();
      selectedFiles.forEach((file) => {
        formData.append('files', file);
      });

      const response = await fetch(`${API_BASE_URL}/batch-predict`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errJson = await response.json();
        throw new Error(errJson.detail || 'Batch processing server error');
      }

      const data = await response.json();
      setBatchResults(data);
    } catch (err) {
      console.error('Batch error:', err);
      setError(err.message || 'Batch classification failed');
    } finally {
      setIsProcessing(false);
    }
  };

  const exportCSV = () => {
    if (!batchResults || !batchResults.results) return;
    const headers = ['Scan_ID', 'Filename', 'Predicted_Stage', 'Stage_Title', 'Severity_Score', 'O_RADS_Category', 'Confidence_Pct', 'Inference_Time_ms'];
    const rows = batchResults.results.map(r => [
      r.scan_id || 'N/A',
      `"${r.filename || 'Scan'}"`,
      r.tumor_stage || 'N/A',
      `"${r.stage_title || 'N/A'}"`,
      r.staging_score || 0,
      `"${r.orads_category || 'N/A'}"`,
      r.confidence_percentage || 'N/A',
      r.inference_time_ms || 'N/A'
    ]);

    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `Batch_Ovarian_Ultrasound_Results_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const clearBatch = () => {
    setSelectedFiles([]);
    setBatchResults(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  return (
    <div>
      {/* Upload Zone Card */}
      <div className="card">
        <h2 className="card-title">
          <FileSpreadsheet size={20} color="var(--color-teal-primary)" />
          <span>Batch Ultrasound Scan Processor</span>
        </h2>
        <p style={{ fontSize: '14px', color: 'var(--color-text-muted)', marginBottom: '16px' }}>
          Upload multiple ultrasound scans (up to 25 files) for high-throughput automated staging, O-RADS scoring, and CSV data export.
        </p>

        {selectedFiles.length === 0 ? (
          <div
            className={`upload-zone ${dragActive ? 'drag-active' : ''}`}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              type="file"
              ref={fileInputRef}
              multiple
              accept="image/*"
              style={{ display: 'none' }}
              onChange={(e) => handleFiles(e.target.files)}
            />
            <div className="upload-icon-container">
              <UploadCloud size={28} />
            </div>
            <div className="upload-title">Drop multiple ultrasound scans here</div>
            <div className="upload-hint">Select multiple PNG, JPG, or BMP images (up to 25 files)</div>
          </div>
        ) : (
          <div>
            <div className="batch-selection-bar">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <CheckCircle2 size={18} color="var(--color-accent-mint)" />
                <strong>{selectedFiles.length} Scans Queued for Processing</strong>
              </div>
              <div style={{ display: 'flex', gap: '8px' }}>
                <button className="btn-secondary" onClick={clearBatch} disabled={isProcessing}>
                  <Trash2 size={15} /> Clear All
                </button>
                <button className="btn-primary" onClick={runBatchInference} disabled={isProcessing}>
                  <Activity size={15} /> {isProcessing ? 'Processing Batch...' : `Execute Batch (${selectedFiles.length} Scans)`}
                </button>
              </div>
            </div>

            {/* Thumbnail queue */}
            <div className="batch-queue-preview">
              {selectedFiles.map((f, i) => (
                <div key={i} className="batch-thumb-item">
                  <span className="thumb-name">{f.name}</span>
                  <span className="thumb-size">{(f.size / 1024).toFixed(0)} KB</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {isProcessing && (
          <div className="loading-card" style={{ marginTop: '20px' }}>
            <Activity size={24} className="spin-icon" color="var(--color-teal-primary)" />
            <div style={{ marginTop: '8px', fontWeight: 600 }}>Executing High-Throughput ONNX Inference...</div>
            <div style={{ fontSize: '13px', color: 'var(--color-text-muted)' }}>
              Benchmarking acoustic parameters and generating multi-stage probability distributions
            </div>
          </div>
        )}

        {error && (
          <div className="card" style={{ marginTop: '16px', borderLeft: '5px solid var(--color-status-red)', background: 'var(--color-status-red-bg)' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '10px', color: 'var(--color-status-red)' }}>
              <AlertCircle size={20} />
              <span>{error}</span>
            </div>
          </div>
        )}
      </div>

      {/* Batch Results Card */}
      {batchResults && (
        <div className="card" style={{ marginTop: '20px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '12px', marginBottom: '16px' }}>
            <div>
              <h3 style={{ fontSize: '17px', fontWeight: 700, margin: 0 }}>Batch Evaluation Summary</h3>
              <div style={{ fontSize: '13px', color: 'var(--color-text-muted)', marginTop: '2px' }}>
                Processed {batchResults.successful_count} scans in {batchResults.batch_time_ms} ms (avg {batchResults.average_time_per_scan_ms} ms/scan)
              </div>
            </div>

            <button className="btn-primary" onClick={exportCSV}>
              <Download size={15} />
              <span>Export CSV Report</span>
            </button>
          </div>

          <div className="table-container">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Scan ID</th>
                  <th>Filename</th>
                  <th>Stage Assessment</th>
                  <th>Severity Score</th>
                  <th>O-RADS Rating</th>
                  <th>Confidence</th>
                  <th>Latency</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {batchResults.results.map((item, idx) => {
                  const score = item.staging_score || 0;
                  const scoreColor = score >= 80 ? '#DC2626' : score >= 55 ? '#D97706' : score >= 25 ? '#2563EB' : '#059669';
                  const stageClass = item.predicted_class || 'benign';
                  return (
                    <tr key={idx}>
                      <td><code style={{ fontSize: '11px' }}>{item.scan_id || `SCAN-${idx+1}`}</code></td>
                      <td style={{ fontWeight: 600 }}>{item.filename}</td>
                      <td>
                        <span className={`stage-pill ${stageClass}`} style={{ fontSize: '12px' }}>
                          {item.tumor_stage || 'Unknown'} — {item.stage_title || 'N/A'}
                        </span>
                      </td>
                      <td>
                        <span style={{ fontWeight: 800, color: scoreColor }}>
                          {score} / 100
                        </span>
                      </td>
                      <td style={{ fontSize: '12px' }}>{item.orads_category || 'O-RADS'}</td>
                      <td><strong>{item.confidence_percentage || 'N/A'}</strong></td>
                      <td>{item.inference_time_ms ? `${item.inference_time_ms} ms` : 'N/A'}</td>
                      <td>
                        {onSelectScan && (
                          <button
                            className="btn-secondary"
                            style={{ padding: '4px 8px', fontSize: '12px' }}
                            onClick={() => onSelectScan(item)}
                          >
                            <Eye size={13} /> View
                          </button>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
