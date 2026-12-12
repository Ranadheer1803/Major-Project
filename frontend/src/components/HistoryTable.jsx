import React, { useState } from 'react';
import { Search, Filter, Eye, AlertTriangle, ShieldCheck, Activity, AlertOctagon, Download, Trash2 } from 'lucide-react';

export default function HistoryTable({ historyLog, onSelectRow, onClearHistory }) {
  const [searchTerm, setSearchTerm] = useState('');
  const [filterClass, setFilterClass] = useState('all');

  const stageBadgeInfo = (row) => {
    const cls = row.predicted_class || 'benign';
    if (cls === 'extreme_stage') {
      return { label: 'Stage III/IV', title: 'Extreme Stage', badgeClass: 'red', icon: AlertOctagon };
    } else if (cls === 'moderate_stage') {
      return { label: 'Stage II', title: 'Moderate Stage', badgeClass: 'amber', icon: AlertTriangle };
    } else if (cls === 'early_stage') {
      return { label: 'Stage I', title: 'Early Stage', badgeClass: 'blue', icon: Activity };
    } else {
      return { label: 'Stage 0', title: 'Benign', badgeClass: 'green', icon: ShieldCheck };
    }
  };

  const scoreBadgeColor = (score) => {
    if (score >= 80) return { bg: '#FEF2F2', text: '#DC2626', border: '#FCA5A5' };
    if (score >= 55) return { bg: '#FFFBEB', text: '#D97706', border: '#FDE68A' };
    if (score >= 25) return { bg: '#EFF6FF', text: '#1D4ED8', border: '#BFDBFE' };
    return { bg: '#ECFDF5', text: '#059669', border: '#A7F3D0' };
  };

  const filtered = historyLog.filter((item) => {
    const term = searchTerm.toLowerCase();
    const matchesSearch =
      (item.filename && item.filename.toLowerCase().includes(term)) ||
      (item.predicted_class && item.predicted_class.toLowerCase().includes(term)) ||
      (item.stage_title && item.stage_title.toLowerCase().includes(term)) ||
      (item.tumor_stage && item.tumor_stage.toLowerCase().includes(term));

    const matchesFilter =
      filterClass === 'all' || (item.predicted_class && item.predicted_class.toLowerCase() === filterClass);

    return matchesSearch && matchesFilter;
  });

  const exportHistoryCSV = () => {
    if (historyLog.length === 0) return;
    const headers = ['Timestamp', 'Filename', 'Stage', 'Stage_Title', 'Severity_Score', 'O_RADS_Category', 'Confidence_Pct', 'Inference_Time_ms'];
    const rows = historyLog.map(r => [
      `"${r.timestamp || ''}"`,
      `"${r.filename || 'Scan'}"`,
      r.tumor_stage || 'N/A',
      `"${r.stage_title || 'N/A'}"`,
      r.staging_score || 0,
      `"${r.orads_category || 'N/A'}"`,
      (r.confidence * 100).toFixed(2),
      r.inference_time_ms || 0
    ]);

    const csvContent = 'data:text/csv;charset=utf-8,' + [headers.join(','), ...rows.map(e => e.join(','))].join('\n');
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement('a');
    link.setAttribute('href', encodedUri);
    link.setAttribute('download', `Ovarian_Tumor_History_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '16px', marginBottom: '20px' }}>
        <div>
          <h2 className="card-title" style={{ margin: 0 }}>
            <span>Staging Classification History Log</span>
          </h2>
          <div style={{ fontSize: '13px', color: 'var(--color-text-muted)', marginTop: '2px' }}>
            Comprehensive diagnostic history log of processed ultrasound scans ({historyLog.length} records)
          </div>
        </div>

        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', alignItems: 'center' }}>
          {/* Search Box */}
          <div style={{ position: 'relative' }}>
            <Search size={16} style={{ position: 'absolute', left: '10px', top: '50%', transform: 'translateY(-50%)', color: 'var(--color-text-muted)' }} />
            <input
              type="text"
              placeholder="Search by filename or stage..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              style={{
                paddingLeft: '32px',
                paddingRight: '12px',
                paddingTop: '8px',
                paddingBottom: '8px',
                border: '1px solid var(--color-border-subtle)',
                borderRadius: 'var(--radius-md)',
                fontSize: '13px',
                outline: 'none',
                width: '220px'
              }}
            />
          </div>

          {/* Filter Dropdown */}
          <select
            value={filterClass}
            onChange={(e) => setFilterClass(e.target.value)}
            style={{
              padding: '8px 12px',
              border: '1px solid var(--color-border-subtle)',
              borderRadius: 'var(--radius-md)',
              fontSize: '13px',
              outline: 'none',
              background: '#FFF'
            }}
          >
            <option value="all">All Stages</option>
            <option value="benign">Stage 0: Benign Only</option>
            <option value="early_stage">Stage I: Early Stage Only</option>
            <option value="moderate_stage">Stage II: Moderate Stage Only</option>
            <option value="extreme_stage">Stage III/IV: Extreme Stage Only</option>
          </select>

          {/* Action Buttons */}
          <button className="btn-secondary" onClick={exportHistoryCSV} title="Download CSV spreadsheet">
            <Download size={14} />
            <span>Export CSV</span>
          </button>

          {onClearHistory && (
            <button className="btn-secondary" onClick={onClearHistory} title="Clear history log">
              <Trash2 size={14} />
              <span>Clear</span>
            </button>
          )}
        </div>
      </div>

      <div className="table-container">
        <table className="data-table">
          <thead>
            <tr>
              <th>Timestamp</th>
              <th>Scan Preview</th>
              <th>Filename</th>
              <th>Diagnostic Stage</th>
              <th>Severity Score</th>
              <th>O-RADS Rating</th>
              <th>Confidence</th>
              <th>Latency</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={9} style={{ textAlign: 'center', padding: '32px', color: 'var(--color-text-muted)' }}>
                  No classification runs match your filter. Upload an ultrasound scan on the "Classify Scan" tab.
                </td>
              </tr>
            ) : (
              filtered.map((row, idx) => {
                const info = stageBadgeInfo(row);
                const BadgeIcon = info.icon;
                const score = typeof row.staging_score === 'number' ? row.staging_score : 0;
                const scoreTheme = scoreBadgeColor(score);
                const thumbSrc = row.original_image_url || row.previewUrl;

                return (
                  <tr key={idx}>
                    <td style={{ color: 'var(--color-text-muted)', fontSize: '13px' }}>{row.timestamp}</td>
                    <td>
                      {thumbSrc ? (
                        <img
                          src={thumbSrc}
                          alt={row.filename}
                          style={{ width: '44px', height: '44px', objectFit: 'cover', borderRadius: '4px', border: '1px solid #E2E8F0' }}
                        />
                      ) : (
                        <div style={{ width: '44px', height: '44px', background: '#F1F5F9', borderRadius: '4px', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '10px', color: '#64748B' }}>
                          Scan
                        </div>
                      )}
                    </td>
                    <td style={{ fontWeight: 600 }}>{row.filename}</td>
                    <td>
                      <span
                        className={`risk-badge ${info.badgeClass}`}
                        style={{ fontSize: '12px', padding: '3px 10px' }}
                      >
                        <BadgeIcon size={13} />
                        <span>{row.stage_title || info.title} ({info.label})</span>
                      </span>
                    </td>
                    <td>
                      <div
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '6px',
                          background: scoreTheme.bg,
                          color: scoreTheme.text,
                          border: `1px solid ${scoreTheme.border}`,
                          padding: '3px 10px',
                          borderRadius: '12px',
                          fontWeight: 800,
                          fontSize: '12px'
                        }}
                      >
                        <span>{score}</span>
                        <span style={{ fontSize: '10px', opacity: 0.8 }}>/ 100</span>
                      </div>
                    </td>
                    <td style={{ fontSize: '12px' }}>
                      {row.orads_category ? row.orads_category.split(' ')[0] : 'O-RADS'}
                    </td>
                    <td style={{ fontWeight: 700 }}>{(row.confidence * 100).toFixed(1)}%</td>
                    <td style={{ fontSize: '13px' }}>{row.inference_time_ms} ms</td>
                    <td>
                      <button
                        className="btn-secondary"
                        style={{ padding: '5px 12px', fontSize: '12px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}
                        onClick={() => onSelectRow(row)}
                      >
                        <Eye size={14} /> View
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
