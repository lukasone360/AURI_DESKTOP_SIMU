import React, { useEffect, useState } from 'react';
import type { Matrix3DResponse, PresetsResponse } from '../types';
import { HelpTip } from './HelpTip';
import { MatrixViewport3D } from './MatrixViewport3D';

interface Props {
  topologies: PresetsResponse['matrix_topologies'];
}

type MatrixStage = 'quad' | 'view3d' | 'pfield';

export const MatrixLabTab: React.FC<Props> = ({ topologies }) => {
  const [topology, setTopology] = useState('fermat_spiral');
  const [stage, setStage] = useState<MatrixStage>('quad');
  const [phantomId, setPhantomId] = useState<'psf_3d_points' | 'cardiac_3d_chamber' | 'vessel_3d_cyst'>('psf_3d_points');
  const [fcMhz, setFcMhz] = useState(3.0);
  const [nx, setNx] = useState(8);
  const [ny, setNy] = useState(8);
  const [pitchMm, setPitchMm] = useState(0.45);
  const [nSparse, setNSparse] = useState(48);
  const [apertureMm, setApertureMm] = useState(7.5);
  const [txMode, setTxMode] = useState<'plane_compound' | 'diverging' | 'focused'>('plane_compound');
  const [sliceZ, setSliceZ] = useState(32);
  const [obPitch, setObPitch] = useState(20);
  const [obRoll, setObRoll] = useState(15);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Matrix3DResponse | null>(null);

  const runSim = async (overrideTopo?: string) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/matrix3d/simulate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topology: overrideTopo ?? topology,
          phantom_id: phantomId,
          fc_mhz: fcMhz,
          nx,
          ny,
          pitch_mm: pitchMm,
          n_sparse_elements: nSparse,
          aperture_diameter_mm: apertureMm,
          tx_mode: txMode,
          slice_z_mm: sliceZ,
          oblique_pitch_deg: obPitch,
          oblique_roll_deg: obRoll,
          grid_n: 52,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || '3D matrix simulation failed');
      }
      setResult(await resp.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runSim('fermat_spiral');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isSparse =
    topology === 'fermat_spiral' || topology === 'concentric_ring' || topology === 'mills_cross';

  return (
    <>
      {/* TOPOLOGY SELECTOR BAR */}
      <div className="exam-bar">
        <div className="exam-list">
          <span className="exam-label">ARRAY</span>
          {topologies.map((t) => (
            <button
              key={t.id}
              className={`exam-btn ${topology === t.id ? 'active' : ''}`}
              onClick={() => {
                setTopology(t.id);
                runSim(t.id);
              }}
            >
              <span className="exam-code">{t.badge.toUpperCase()}</span>
              <span>{t.name}</span>
            </button>
          ))}
        </div>

        <div className="view-switcher">
          <button
            className={`view-switch-btn ${stage === 'quad' ? 'active' : ''}`}
            onClick={() => setStage('quad')}
          >
            Quad Slices
          </button>
          <button
            className={`view-switch-btn ${stage === 'view3d' ? 'active' : ''}`}
            onClick={() => setStage('view3d')}
          >
            3D Matrix
          </button>
          <button
            className={`view-switch-btn ${stage === 'pfield' ? 'active' : ''}`}
            onClick={() => setStage('pfield')}
          >
            Pressure Field
          </button>
        </div>
      </div>

      {/* MAIN CONSOLE BODY */}
      <div className="console-body">
        <section className="monitor-area">
          {error && <div className="error-bar">ERROR: {error}</div>}

          {stage === 'quad' && result && (
            <div className="quad-grid">
              <div className="quad-cell">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">XZ AZIMUTH · DEPTH</span>
                  <span className="dicom-pane-tech">Y = {result.slice_positions.y_mm} mm</span>
                </div>
                <div className="quad-img-wrap">
                  <img src={result.slices.xz_png} alt="XZ" />
                </div>
              </div>
              <div className="quad-cell">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">YZ ELEVATION · DEPTH</span>
                  <span className="dicom-pane-tech">X = {result.slice_positions.x_mm} mm</span>
                </div>
                <div className="quad-img-wrap">
                  <img src={result.slices.yz_png} alt="YZ" />
                </div>
              </div>
              <div className="quad-cell">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">XY CORONAL C-SCAN</span>
                  <span className="dicom-pane-tech" style={{ color: 'var(--gt)' }}>
                    Z = {result.slice_positions.z_mm} mm
                  </span>
                </div>
                <div className="quad-img-wrap">
                  <img src={result.slices.xy_png} alt="XY" />
                </div>
              </div>
              <div className="quad-cell">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">
                    <span className="indicator-dot" style={{ background: 'var(--belt)' }} />
                    ELECTRONIC OBLIQUE DISSECTION
                  </span>
                  <span className="dicom-pane-tech" style={{ color: 'var(--belt)' }}>
                    PITCH {result.slice_positions.oblique_pitch_deg}° · ROLL {result.slice_positions.oblique_roll_deg}°
                  </span>
                </div>
                <div className="quad-img-wrap">
                  <img src={result.slices.oblique_png} alt="Oblique" />
                </div>
              </div>
            </div>
          )}

          {stage === 'view3d' && (
            <div className="stage-pad">
              <MatrixViewport3D data={result} />
            </div>
          )}

          {stage === 'pfield' && result && (
            <div className="dicom-dual">
              <div className="dicom-pane">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">3D PRESSURE FIELD · XZ (PFIELD3)</span>
                  <span className="dicom-pane-tech">-45 TO 0 dB</span>
                </div>
                <div className="dicom-viewport-wrap">
                  <img
                    src={result.slices.pfield_xz_png}
                    alt="pfield3 XZ"
                    style={{ maxWidth: 420, width: '100%', border: '1px solid #1b1f26' }}
                  />
                </div>
              </div>
              <div className="dicom-pane">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">3D PRESSURE FIELD · YZ (PFIELD3)</span>
                  <span className="dicom-pane-tech">-45 TO 0 dB</span>
                </div>
                <div className="dicom-viewport-wrap">
                  <img
                    src={result.slices.pfield_yz_png}
                    alt="pfield3 YZ"
                    style={{ maxWidth: 420, width: '100%', border: '1px solid #1b1f26' }}
                  />
                </div>
              </div>
            </div>
          )}

          {/* HARDWARE PHYSICS TELEMETRY FOOTER */}
          {result && (
            <div className="telemetry-footer">
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                <span>
                  <span className="metric-k">CHANNELS </span>
                  <strong style={{ color: 'var(--fg-0)' }}>{result.hardware_metrics.n_elements}</strong>
                </span>
                <span>
                  <span className="metric-k">APERTURE </span>
                  <strong style={{ color: 'var(--fg-0)' }}>
                    {result.topology.aperture_x_mm}×{result.topology.aperture_y_mm} mm
                  </strong>
                </span>
                <span>
                  <span className="metric-k">3D PSF </span>
                  <strong style={{ color: 'var(--belt)' }}>
                    {result.hardware_metrics.fwhm_axial_mm !== null
                      ? `${result.hardware_metrics.fwhm_axial_mm} / ${result.hardware_metrics.fwhm_lateral_mm} / ${result.hardware_metrics.fwhm_elevational_mm} mm`
                      : 'N/A'}
                  </strong>
                </span>
                <span>
                  <span className="metric-k">PSL </span>
                  <strong style={{ color: 'var(--fg-0)' }}>
                    {result.hardware_metrics.peak_sidelobe_db !== null
                      ? `${result.hardware_metrics.peak_sidelobe_db} dB`
                      : '—'}
                  </strong>
                </span>
                <span>
                  <span className="metric-k">p/λ </span>
                  <strong
                    style={{
                      color:
                        result.hardware_metrics.pitch_over_lambda > 1.0
                          ? 'var(--gt)'
                          : 'var(--belt)',
                    }}
                  >
                    {result.hardware_metrics.pitch_over_lambda}λ
                  </strong>
                </span>
                <span>
                  <span className="metric-k">RF LINK </span>
                  <strong style={{ color: 'var(--fg-0)' }}>{result.hardware_metrics.est_rf_rate_mb_s} MB/s</strong>
                </span>
              </div>
              <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--fg-2)' }}>
                SIMUS3 + DASMTX3 · {result.runtime_s}s
              </span>
            </div>
          )}
        </section>

        {/* RIGHT INSTRUMENT RAIL */}
        <aside className="instrument-rail">
          <div className="rail-section">
            <div className="rail-heading">3D TARGET & TRANSMIT</div>
            <div className="param-list">
              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    3D Phantom
                    <HelpTip text="Choose 3D point targets to measure exact Axial/Lateral/Elevational resolution, or 3D cardiac/vessel volumes." />
                  </span>
                </div>
                <select value={phantomId} onChange={(e) => setPhantomId(e.target.value as typeof phantomId)}>
                  <option value="psf_3d_points">3D Point Targets (PSF)</option>
                  <option value="cardiac_3d_chamber">3D Cardiac Chamber</option>
                  <option value="vessel_3d_cyst">3D Oblique Vessel & Nodule</option>
                </select>
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    3D TX Law
                    <HelpTip text="Multi-angle 3D plane-wave or diverging-wave compounding in PyMUST simus3." />
                  </span>
                </div>
                <select value={txMode} onChange={(e) => setTxMode(e.target.value as typeof txMode)}>
                  <option value="plane_compound">5-Angle 3D Plane Wave</option>
                  <option value="diverging">3D Diverging Wave</option>
                  <option value="focused">3D Single Focus</option>
                </select>
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span>Frequency (fc)</span>
                  <span className="param-val">{fcMhz.toFixed(1)} MHz</span>
                </div>
                <input type="range" min={1.5} max={6.5} step={0.25} value={fcMhz} onChange={(e) => setFcMhz(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="rail-section">
            <div className="rail-heading">MATRIX GEOMETRY</div>
            <div className="param-list">
              {isSparse ? (
                <>
                  <div className="param-item">
                    <div className="param-head">
                      <span className="param-label-wrap">
                        Sparse Elements
                        <HelpTip text="Total active piezo channels. Sparse patterns break periodic grating lobes at far lower channel counts." />
                      </span>
                      <span className="param-val">{nSparse} ch</span>
                    </div>
                    <input type="range" min={16} max={96} step={8} value={nSparse} onChange={(e) => setNSparse(Number(e.target.value))} />
                  </div>
                  <div className="param-item">
                    <div className="param-head">
                      <span>Aperture Diameter</span>
                      <span className="param-val">{apertureMm.toFixed(1)} mm</span>
                    </div>
                    <input type="range" min={4.0} max={14.0} step={0.5} value={apertureMm} onChange={(e) => setApertureMm(Number(e.target.value))} />
                  </div>
                </>
              ) : (
                <>
                  <div className="param-item">
                    <div className="param-head">
                      <span>Grid Elements</span>
                      <span className="param-val">{nx} × {ny}</span>
                    </div>
                    <input
                      type="range"
                      min={4}
                      max={12}
                      step={2}
                      value={nx}
                      onChange={(e) => {
                        setNx(Number(e.target.value));
                        if (topology === 'dense_grid') setNy(Number(e.target.value));
                      }}
                    />
                  </div>
                  <div className="param-item">
                    <div className="param-head">
                      <span>Element Pitch</span>
                      <span className="param-val">{pitchMm.toFixed(2)} mm</span>
                    </div>
                    <input type="range" min={0.25} max={0.95} step={0.05} value={pitchMm} onChange={(e) => setPitchMm(Number(e.target.value))} />
                  </div>
                </>
              )}
            </div>
          </div>

          <div className="rail-section">
            <div className="rail-heading">ELECTRONIC DISSECTION PLANE</div>
            <div className="param-list">
              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    C-Scan Depth (Z)
                    <HelpTip text="Depth of the horizontal XY coronal slice reconstructed directly via dasmtx3." />
                  </span>
                  <span className="param-val">{sliceZ} mm</span>
                </div>
                <input type="range" min={20} max={44} step={1} value={sliceZ} onChange={(e) => setSliceZ(Number(e.target.value))} />
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Oblique Pitch
                    <HelpTip text="Electronically tilts the doctor's requested dissection slice without physically moving the array." />
                  </span>
                  <span className="param-val">{obPitch}°</span>
                </div>
                <input type="range" min={-40} max={40} step={5} value={obPitch} onChange={(e) => setObPitch(Number(e.target.value))} />
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span>Oblique Roll</span>
                  <span className="param-val">{obRoll}°</span>
                </div>
                <input type="range" min={-40} max={40} step={5} value={obRoll} onChange={(e) => setObRoll(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="rail-actions">
            <button className="btn-acquire" disabled={loading} onClick={() => runSim()}>
              {loading ? <><span className="spinner" /> COMPUTING 3D...</> : 'ACQUIRE 3D VOLUME'}
            </button>
          </div>
        </aside>
      </div>
    </>
  );
};
