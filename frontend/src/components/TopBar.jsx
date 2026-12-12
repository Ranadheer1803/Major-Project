import React from 'react';
import { AlertTriangle, Server, Menu } from 'lucide-react';

export default function TopBar({ title, backendStatus, collapsed, setCollapsed }) {
  return (
    <header className="top-bar">
      <div className="top-bar-left">
        <button className="sidebar-toggle-btn" onClick={() => setCollapsed(!collapsed)}>
          <Menu size={20} />
        </button>
        <h1 className="page-title">{title}</h1>
      </div>

      <div className="top-bar-right">
        <div className="disclaimer-badge">
          <AlertTriangle size={14} />
          <span>Research Prototype — Not for Clinical Use</span>
        </div>

        <div className="status-indicator" title={backendStatus?.inference_engine || 'Connecting...'}>
          <div className="status-dot" style={{ background: backendStatus?.status === 'online' ? '#059669' : '#DC2626' }} />
          <span>{backendStatus?.status === 'online' ? 'API Online' : 'API Offline'}</span>
        </div>
      </div>
    </header>
  );
}
