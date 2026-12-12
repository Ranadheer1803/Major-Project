import React, { useRef, useState, useEffect } from 'react';
import { UploadCloud, Image as ImageIcon, X, Play, Sparkles } from 'lucide-react';
import { API_BASE_URL } from '../apiConfig';

export default function UploadZone({ onClassify, isProcessing, processingStage }) {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [fileDimensions, setFileDimensions] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [samples, setSamples] = useState([]);

  // Fetch sample images from backend
  useEffect(() => {
    fetch(`${API_BASE_URL}/sample-images`)
      .then(res => res.json())
      .then(data => setSamples(data.samples || []))
      .catch(err => console.log('Sample images offline:', err));
  }, []);

  const handleFileChange = (file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      alert('Please upload a valid image file (PNG, JPG, JPEG, BMP).');
      return;
    }
    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);

    // Get image dimensions
    const img = new Image();
    img.src = url;
    img.onload = () => {
      setFileDimensions(`${img.width} × ${img.height} px`);
    };
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileChange(e.dataTransfer.files[0]);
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

  const clearSelection = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setFileDimensions(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const loadSample = async (sample) => {
    try {
      const response = await fetch(`${API_BASE_URL}${sample.url}`);
      const blob = await response.blob();
      const file = new File([blob], sample.filename, { type: 'image/png' });
      handleFileChange(file);
    } catch (err) {
      console.error('Failed to load sample:', err);
    }
  };

  return (
    <div className="card">
      <h2 className="card-title">
        <ImageIcon size={20} />
        <span>Ultrasound Image Input</span>
      </h2>

      {/* Drag & Drop Area */}
      {!previewUrl ? (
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
            style={{ display: 'none' }}
            accept="image/*"
            onChange={(e) => handleFileChange(e.target.files[0])}
          />

          <div className="upload-icon-container">
            <UploadCloud size={28} />
          </div>
          <div className="upload-title">Drag & drop ultrasound scan here</div>
          <div className="upload-hint">Supports PNG, JPG, JPEG, BMP formats (Max 20MB)</div>
        </div>
      ) : (
        /* Image Preview Box */
        <div className="preview-container">
          <img src={previewUrl} alt="Ultrasound Preview" className="preview-image" />
          <div className="preview-details">
            <div className="preview-filename">{selectedFile?.name || 'Ultrasound_Scan.png'}</div>
            <div className="preview-meta">
              <span>{fileDimensions || 'Calculating...'}</span> •{' '}
              <span>{selectedFile ? (selectedFile.size / 1024).toFixed(1) + ' KB' : 'Sample'}</span>
            </div>
            <div style={{ marginTop: '8px' }}>
              <span style={{ fontSize: '12px', background: '#E2E8F0', padding: '2px 8px', borderRadius: '4px' }}>
                Format: 3-Channel RGB Normalized
              </span>
            </div>
          </div>
          <button className="btn-secondary" onClick={clearSelection} disabled={isProcessing}>
            <X size={16} /> Replace Image
          </button>
        </div>
      )}

      {/* Pre-loaded Sample Images for 1-Click Test Drive */}
      {samples.length > 0 && !previewUrl && (
        <div style={{ marginTop: '20px' }}>
          <div style={{ fontSize: '13px', fontWeight: 600, color: 'var(--color-text-muted)', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Sparkles size={14} color="var(--color-accent-mint)" />
            <span>Or click a pre-loaded sample ultrasound image:</span>
          </div>
          <div className="sample-images-row">
            {samples.map((s, i) => (
              <div key={i} className="sample-chip" onClick={() => loadSample(s)}>
                <img src={`${API_BASE_URL}${s.url}`} alt={s.label} className="sample-thumb" />
                <span style={{ fontSize: '13px', fontWeight: 500 }}>{s.label}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Classify Primary Button */}
      <div style={{ marginTop: '24px', display: 'flex', justifyContent: 'flex-end' }}>
        <button
          className="btn-primary"
          disabled={!selectedFile || isProcessing}
          onClick={() => onClassify(selectedFile, previewUrl)}
        >
          <Play size={16} />
          <span>{isProcessing ? processingStage || 'Processing...' : 'Classify Image'}</span>
        </button>
      </div>
    </div>
  );
}
