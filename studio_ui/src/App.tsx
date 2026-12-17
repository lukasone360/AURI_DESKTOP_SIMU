import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import type { PresetsResponse } from './types';
import { BeltStudioTab } from './components/BeltStudioTab';
import { MatrixLabTab } from './components/MatrixLabTab';

type ConsoleMode = 'belt' | 'matrix3d';

export const App: React.FC = () => {
  const [mode, setMode] = useState<ConsoleMode>('belt');
  const [presets, setPresets] = useState<PresetsResponse | null>(null);
  const [pymustVersion, setPymustVersion] = useState('0.1.9');
  const [showPhysics, setShowPhysics] = useState(false);

  useEffect(() => {
    fetch('/api/presets')
      .then((r) => r.json())
      .then((d: PresetsResponse) => setPresets(d))
      .catch(() => {});
    fetch('/api/health')
      .then((r) => r.json())
      .then((h) => {
        if (h.pymust_version) setPymustVersion(h.pymust_version);
      })
      .catch(() => {});
  }, []);

  return (
    <div className="console-root">
      <header className="console-header">
        <div className="console-brand">
          <span className="wordmark">AURI</span>
          <span className="wordmark-sep" />
          <span className="wordmark-sub">Acoustic Workstation</span>
        </div>

        <nav className="mode-tabs">
          <button
            className={`mode-tab ${mode === 'belt' ? 'active' : ''}`}
            onClick={() => setMode('belt')}
          >
            Belt vs. Handheld
          </button>
          <button
            className={`mode-tab ${mode === 'matrix3d' ? 'active' : ''}`}
            onClick={() => setMode('matrix3d')}
          >
            3D Piezo Matrix
          </button>
        </nav>

        <div className="header-meta">
          <span className="status-tag">PYMUST {pymustVersion}</span>
          <button className="ghost-btn" onClick={() => setShowPhysics(true)}>
            Physics Spec
          </button>
        </div>
      </header>

      {mode === 'belt' && <BeltStudioTab presets={presets?.belt_presets ?? []} />}
      {mode === 'matrix3d' && <MatrixLabTab topologies={presets?.matrix_topologies ?? []} />}

      {showPhysics && presets && (
        <div className="modal-backdrop" onClick={() => setShowPhysics(false)}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
              <span style={{ fontSize: 12, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase' }}>
                Physics Specification & Model Boundaries
              </span>
              <button className="ghost-btn" style={{ padding: 4 }} onClick={() => setShowPhysics(false)}>
                <X size={14} />
              </button>
            </div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--fg-1)', marginBottom: 14 }}>
              {presets.physics_disclosure.engine}
            </div>
            <div style={{ fontSize: 10.5, fontWeight: 700, letterSpacing: '0.1em', color: 'var(--belt)', marginBottom: 6 }}>
              STRICTLY MODELED IN PYMUST LINEAR ACOUSTICS
            </div>
            <ul style={{ margin: '0 0 16px 0', paddingLeft: 18, color: 'var(--fg-1)', fontSize: 12, lineHeight: 1.6 }}>
              {presets.physics_disclosure.strictly_modeled.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
            <div style={{ fontSize: 10.5, fontWeight: 700, letterSpacing: '0.1em', color: 'var(--gt)', marginBottom: 6 }}>
              EXPLICIT MODEL BOUNDARIES
            </div>
            <ul style={{ margin: 0, paddingLeft: 18, color: 'var(--fg-1)', fontSize: 12, lineHeight: 1.6 }}>
              {presets.physics_disclosure.explicit_model_boundaries.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
};
