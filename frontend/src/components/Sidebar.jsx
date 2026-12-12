import React from 'react';
import { LayoutDashboard, Upload, History, Cpu, BookOpen, Layers, FileSpreadsheet, ChevronLeft, ChevronRight } from 'lucide-react';

export default function Sidebar({ activeTab, setActiveTab, collapsed, setCollapsed }) {
  const navItems = [
    { id: 'classify', label: 'Analyze Scan', icon: Upload },
    { id: 'compare', label: '4-Stage Walkthrough', icon: Layers },
    { id: 'batch', label: 'Batch Processing', icon: FileSpreadsheet },
    { id: 'dashboard', label: 'System Overview', icon: LayoutDashboard },
    { id: 'history', label: 'History Log', icon: History },
    { id: 'model-info', label: 'Model Specs & Edge', icon: Cpu },
    { id: 'about', label: 'About & O-RADS', icon: BookOpen },
  ];

  return (
    <aside className={`sidebar ${collapsed ? 'collapsed' : ''}`}>
      <div className="sidebar-header">
        <div className="sidebar-logo">OT</div>
        {!collapsed && (
          <div className="sidebar-title-group">
            <div className="sidebar-title">Ovarian AI</div>
            <div className="sidebar-subtitle">BEC785 Phase 1</div>
          </div>
        )}
      </div>

      <nav className="sidebar-nav">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              className={`nav-item ${isActive ? 'active' : ''}`}
              onClick={() => setActiveTab(item.id)}
              title={collapsed ? item.label : ''}
            >
              <Icon className="nav-icon" />
              {!collapsed && <span>{item.label}</span>}
            </button>
          );
        })}
      </nav>

      <div style={{ padding: '16px', borderTop: '1px solid rgba(255,255,255,0.08)' }}>
        <button
          className="nav-item"
          style={{ width: '100%', justifyContent: collapsed ? 'center' : 'flex-start' }}
          onClick={() => setCollapsed(!collapsed)}
        >
          {collapsed ? <ChevronRight className="nav-icon" /> : <ChevronLeft className="nav-icon" />}
          {!collapsed && <span>Collapse Sidebar</span>}
        </button>
      </div>
    </aside>
  );
}
