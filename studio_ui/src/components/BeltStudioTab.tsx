import React, { useEffect, useState } from 'react';
import type {
  BeltCompareResponse,
  MotorOptimizeResponse,
  PhantomId,
  PresetsResponse,
} from '../types';
import { BeltViewport3D } from './BeltViewport3D';
import { BModeOverlayCanvas } from './BModeOverlayCanvas';
import { HelpTip } from './HelpTip';

interface Props {
  presets: PresetsResponse['belt_presets'];
}

type StageMode = 'dual' | 'pods' | 'geometry3d' | 'motor';

export const BeltStudioTab: React.FC<Props> = ({ presets }) => {
  const [phantomId, setPhantomId] = useState<PhantomId>('heart_short_axis');
  const [stageMode, setStageMode] = useState<StageMode>('dual');

  const [enableRibs, setEnableRibs] = useState(true);
  const [nPods, setNPods] = useState(5);
  const [arcSpan, setArcSpan] = useState(68);
  const [fcMhz, setFcMhz] = useState(3.0);
  const [nelements, setNelements] = useState(48);
  const [sequence, setSequence] = useState<'diverging' | 'cpwc' | 'focused_scan' | 'single_focused'>('diverging');
  const [nAngles, setNAngles] = useState(7);
  const [fusionMode, setFusionMode] = useState<'weighted_snr' | 'incoherent_rms' | 'coherent'>('weighted_snr');
  const [poseJitterMm, setPoseJitterMm] = useState(0.0);
  const [heteroFreq, setHeteroFreq] = useState(false);
  const [dynamicRange, setDynamicRange] = useState(48);

  const [showSeg, setShowSeg] = useState(true);
  const [showGt, setShowGt] = useState(false);
  const [showOcc, setShowOcc] = useState(false);
  const [highlightPod, setHighlightPod] = useState<number | null>(null);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<BeltCompareResponse | null>(null);

  const [motorLoading, setMotorLoading] = useState(false);
  const [motorResult, setMotorResult] = useState<MotorOptimizeResponse | null>(null);

  const runSimulation = async (
    override?: Partial<{
      phantom_id: PhantomId;
      enable_ribs: boolean;
      n_pods: number;
      arc_span_deg: number;
      fc_mhz: number;
    }>
  ) => {
    setLoading(true);
    setError(null);
    try {
      const payload = {
        phantom_id: override?.phantom_id ?? phantomId,
        enable_ribs: override?.enable_ribs ?? enableRibs,
        n_pods: override?.n_pods ?? nPods,
        arc_span_deg: override?.arc_span_deg ?? arcSpan,
        fc_mhz: override?.fc_mhz ?? fcMhz,
        nelements,
        sequence,
        n_angles: nAngles,
        fusion_mode: fusionMode,
        pose_jitter_mm: poseJitterMm,
        heterogeneous_freq: heteroFreq,
        dynamic_range_db: dynamicRange,
        grid_size: 150,
      };
      const resp = await fetch('/api/belt/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || 'Acquisition failed');
      }
      setResult(await resp.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const runMotorSweep = async () => {
    setMotorLoading(true);
    setError(null);
    setStageMode('motor');
    try {
      const resp = await fetch('/api/belt/optimize-motor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          phantom_id: phantomId,
          enable_ribs: enableRibs,
          pod_arc_angle_deg: -26.0,
          fc_mhz: fcMhz,
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ detail: resp.statusText }));
        throw new Error(err.detail || 'Motor sweep failed');
      }
      setMotorResult(await resp.json());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setMotorLoading(false);
    }
  };

  useEffect(() => {
    runSimulation({
      phantom_id: 'heart_short_axis',
      enable_ribs: true,
      n_pods: 5,
      arc_span_deg: 68,
      fc_mhz: 3.0,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectPreset = (p: PresetsResponse['belt_presets'][number]) => {
    const d = p.defaults;
    const nextRibs = Boolean(d.enable_ribs ?? true);
    const nextPods = Number(d.n_pods ?? 5);
    const nextArc = Number(d.arc_span_deg ?? 68);
    const nextFc = Number(d.fc_mhz ?? 3.0);
    setPhantomId(p.id);
    setEnableRibs(nextRibs);
    setNPods(nextPods);
    setArcSpan(nextArc);
    setFcMhz(nextFc);
    setMotorResult(null);
    if (stageMode === 'motor') setStageMode('dual');
    runSimulation({
      phantom_id: p.id,
      enable_ribs: nextRibs,
      n_pods: nextPods,
      arc_span_deg: nextArc,
      fc_mhz: nextFc,
    });
  };

  const fmtDelta = (v: number, suffix = '', digits = 2) =>
    `${v >= 0 ? '+' : ''}${v.toFixed(digits)}${suffix}`;

  const activePreset = presets.find((p) => p.id === phantomId);

  return (
    <>
      {/* CLINICAL EXAM / MANACHIM BAR */}
      <div className="exam-bar">
        <div className="exam-list">
          <span className="exam-label">VIEW</span>
          {presets.map((p) => (
            <button
              key={p.id}
              className={`exam-btn ${phantomId === p.id ? 'active' : ''}`}
              onClick={() => selectPreset(p)}
              title={p.description}
            >
              <span className="exam-code">{p.code}</span>
              <span>{p.title}</span>
            </button>
          ))}
        </div>

        <div className="view-switcher">
          <button
            className={`view-switch-btn ${stageMode === 'dual' ? 'active' : ''}`}
            onClick={() => setStageMode('dual')}
          >
            Dual B-Mode
          </button>
          <button
            className={`view-switch-btn ${stageMode === 'pods' ? 'active' : ''}`}
            onClick={() => setStageMode('pods')}
          >
            Pods ({result?.belt.pods.length ?? nPods})
          </button>
          <button
            className={`view-switch-btn ${stageMode === 'geometry3d' ? 'active' : ''}`}
            onClick={() => setStageMode('geometry3d')}
          >
            3D Belt
          </button>
          <button
            className={`view-switch-btn ${stageMode === 'motor' ? 'active' : ''}`}
            onClick={() => setStageMode('motor')}
          >
            Motor Sweep
          </button>
        </div>
      </div>

      {/* MAIN CONSOLE BODY */}
      <div className="console-body">
        {/* LEFT: PURE BLACK CLINICAL MONITOR */}
        <section className="monitor-area">
          {error && <div className="error-bar">ERROR: {error}</div>}

          {stageMode === 'dual' && (
            <div className="dicom-dual">
              {/* LEFT PANE: HANDHELD BASELINE */}
              <div className="dicom-pane">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">
                    <span className="indicator-dot" style={{ background: 'var(--handheld)' }} />
                    SINGLE HANDHELD · 0°
                  </span>
                  <span className="dicom-pane-tech">
                    {fcMhz.toFixed(1)} MHz · {nelements} CH · {sequence.toUpperCase()}
                  </span>
                </div>

                <div className="dicom-viewport-wrap">
                  {result ? (
                    <BModeOverlayCanvas
                      pngUrl={result.handheld.bmode_png}
                      bounds={result.grid_bounds_mm}
                      cornerAnnotation={[
                        `${activePreset?.code ?? 'EXAM'} · REF`,
                        `${fcMhz.toFixed(1)} MHz`,
                        `DR ${dynamicRange} dB`,
                        `${nAngles} TX`,
                      ]}
                      segmentation={result.handheld.segmentation}
                      occluders={result.phantom.occluders}
                      showSegmentation={showSeg}
                      showGroundTruth={showGt}
                      showOccluders={showOcc}
                      contourColor="#cc5a62"
                    />
                  ) : (
                    <span style={{ color: 'var(--fg-2)', fontFamily: 'var(--font-mono)' }}>
                      ACQUIRING PYMUST RF...
                    </span>
                  )}
                </div>

                {result && (
                  <div className="dicom-metrics-bar">
                    <div className="metric-item">
                      <span className="metric-k">360° Wall</span>
                      <span className="metric-v">
                        {result.handheld.metrics.wall_completeness_pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-k">gCNR</span>
                      <span className="metric-v">{result.handheld.metrics.gcnr.toFixed(3)}</span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-k">Dice</span>
                      <span className="metric-v">{result.handheld.metrics.dice_score.toFixed(3)}</span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-k">CNR</span>
                      <span className="metric-v">{result.handheld.metrics.cnr.toFixed(2)}</span>
                    </div>
                  </div>
                )}
              </div>

              {/* RIGHT PANE: AURI MULTI-PERSPECTIVE BELT */}
              <div className="dicom-pane">
                <div className="dicom-pane-head">
                  <span className="dicom-pane-title">
                    <span className="indicator-dot" style={{ background: 'var(--belt)' }} />
                    AURI BELT · {result?.belt.pods.length ?? nPods} PODS ({arcSpan}°)
                  </span>
                  <span className="dicom-pane-tech">
                    {fusionMode.toUpperCase()} · {result ? `${result.total_runtime_s}s` : '—'}
                  </span>
                </div>

                <div className="dicom-viewport-wrap">
                  {result ? (
                    <BModeOverlayCanvas
                      pngUrl={result.belt.bmode_png}
                      bounds={result.grid_bounds_mm}
                      cornerAnnotation={[
                        `${activePreset?.code ?? 'EXAM'} · BELT`,
                        `${result.belt.pods.length} PODS · ${arcSpan}°`,
                        `DR ${dynamicRange} dB`,
                        poseJitterMm > 0 ? `JITTER ±${poseJitterMm.toFixed(1)}mm` : 'LOCKED',
                      ]}
                      segmentation={result.belt.segmentation}
                      occluders={result.phantom.occluders}
                      showSegmentation={showSeg}
                      showGroundTruth={showGt}
                      showOccluders={showOcc}
                      contourColor="#2fb5a6"
                    />
                  ) : (
                    <span style={{ color: 'var(--fg-2)', fontFamily: 'var(--font-mono)' }}>
                      ACQUIRING PYMUST RF...
                    </span>
                  )}
                </div>

                {result && (
                  <div className="dicom-metrics-bar">
                    <div className="metric-item">
                      <span className="metric-k">360° Wall</span>
                      <span className="metric-v">
                        {result.belt.metrics.wall_completeness_pct.toFixed(1)}%
                      </span>
                      <span
                        className={`metric-delta ${result.deltas.wall_completeness_delta < 0 ? 'neg' : ''}`}
                      >
                        {fmtDelta(result.deltas.wall_completeness_delta, '%', 1)}
                      </span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-k">gCNR</span>
                      <span className="metric-v">{result.belt.metrics.gcnr.toFixed(3)}</span>
                      <span className={`metric-delta ${result.deltas.gcnr_delta < 0 ? 'neg' : ''}`}>
                        {fmtDelta(result.deltas.gcnr_delta, '', 3)}
                      </span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-k">Dice</span>
                      <span className="metric-v">{result.belt.metrics.dice_score.toFixed(3)}</span>
                      <span className={`metric-delta ${result.deltas.dice_delta < 0 ? 'neg' : ''}`}>
                        {fmtDelta(result.deltas.dice_delta, '', 3)}
                      </span>
                    </div>
                    <div className="metric-item">
                      <span className="metric-k">CNR</span>
                      <span className="metric-v">{result.belt.metrics.cnr.toFixed(2)}</span>
                      <span className={`metric-delta ${result.deltas.cnr_delta < 0 ? 'neg' : ''}`}>
                        {fmtDelta(result.deltas.cnr_delta, '', 2)}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {stageMode === 'pods' && result && (
            <div className="stage-pad">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="dicom-pane-title">
                  INDIVIDUAL POD RECONSTRUCTIONS ON SHARED GLOBAL DISSECTION GRID
                </span>
                <span className="dicom-pane-tech">
                  {result.belt.pods.length} INDEPENDENT PYMUST ACQUISITIONS
                </span>
              </div>
              <div className="pod-grid">
                {result.belt.pods.map((p) => (
                  <div
                    key={p.pod_spec.pod_id}
                    className="pod-tile"
                    onMouseEnter={() => setHighlightPod(p.pod_spec.pod_id)}
                    onMouseLeave={() => setHighlightPod(null)}
                  >
                    <img src={p.bmode_png} alt={`Pod ${p.pod_spec.pod_id + 1}`} />
                    <div className="pod-tile-meta">
                      <div style={{ color: 'var(--fg-0)', fontWeight: 700 }}>
                        POD {p.pod_spec.pod_id + 1} · ARC {p.pod_spec.arc_angle_deg >= 0 ? '+' : ''}
                        {p.pod_spec.arc_angle_deg.toFixed(0)}°
                      </div>
                      <div>
                        MOTOR TILT {p.pod_spec.motor_tilt_deg >= 0 ? '+' : ''}
                        {p.pod_spec.motor_tilt_deg.toFixed(1)}° · {p.pod_spec.fc_mhz} MHz
                      </div>
                      <div style={{ color: p.rib_shadow_pct > 25 ? 'var(--gt)' : 'var(--belt)' }}>
                        RIB OCCLUSION {p.rib_shadow_pct.toFixed(0)}%
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {stageMode === 'geometry3d' && (
            <div className="stage-pad">
              <BeltViewport3D data={result} highlightPodId={highlightPod} />
            </div>
          )}

          {stageMode === 'motor' && (
            <div className="stage-pad">
              {!motorResult && !motorLoading && (
                <div style={{ padding: 32, textAlign: 'center', color: 'var(--fg-1)' }}>
                  <div style={{ marginBottom: 12 }}>
                    Sweep a lateral belt pod (-26°) across micro-motor gimbal angles (-24° to +24°) to locate the highest-clarity intercostal acoustic window.
                  </div>
                  <button className="btn-acquire" style={{ maxWidth: 240 }} onClick={runMotorSweep}>
                    Run Micro-Motor Sweep
                  </button>
                </div>
              )}
              {motorLoading && (
                <div style={{ padding: 48, textAlign: 'center', color: 'var(--fg-1)', fontFamily: 'var(--font-mono)' }}>
                  SWEEPING MICRO-MOTOR ANGLES IN PYMUST...
                </div>
              )}
              {motorResult && (
                <>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontFamily: 'var(--font-mono)', fontSize: 11 }}>
                    <span>POD ARC {motorResult.pod_arc_angle_deg}° · LABEL-FREE ACOUSTIC WINDOW OPTIMIZER</span>
                    <span style={{ color: 'var(--belt)' }}>
                      OPTIMAL TILT: {motorResult.optimal_motor_tilt_deg >= 0 ? '+' : ''}
                      {motorResult.optimal_motor_tilt_deg}° (SCORE {motorResult.baseline_score} → {motorResult.optimal_score})
                    </span>
                  </div>
                  <svg className="motor-plot" viewBox="0 0 600 160">
                    {(() => {
                      const pts = motorResult.sweep;
                      const maxS = Math.max(...pts.map((p) => p.acoustic_objective), 1e-3);
                      const minS = Math.min(...pts.map((p) => p.acoustic_objective), 0);
                      const span = Math.max(maxS - minS, 1e-3);
                      const path = pts
                        .map((p, i) => {
                          const x = 40 + (i / Math.max(pts.length - 1, 1)) * 520;
                          const y = 128 - ((p.acoustic_objective - minS) / span) * 102;
                          return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
                        })
                        .join(' ');
                      return (
                        <>
                          <line x1="40" y1="132" x2="560" y2="132" stroke="#252a32" strokeWidth="1" />
                          <path d={path} fill="none" stroke="#ec661c" strokeWidth="1.8" />
                          {pts.map((p, i) => {
                            const x = 40 + (i / Math.max(pts.length - 1, 1)) * 520;
                            const y = 128 - ((p.acoustic_objective - minS) / span) * 102;
                            const isBest = p.motor_tilt_deg === motorResult.optimal_motor_tilt_deg;
                            return (
                              <g key={i}>
                                <circle
                                  cx={x}
                                  cy={y}
                                  r={isBest ? 4.5 : 2.8}
                                  fill={isBest ? '#2fb5a6' : '#edf0f4'}
                                />
                                <text
                                  x={x}
                                  y={148}
                                  textAnchor="middle"
                                  fill={isBest ? '#2fb5a6' : '#68717e'}
                                  fontSize="10"
                                  fontFamily="monospace"
                                >
                                  {p.motor_tilt_deg}°
                                </text>
                              </g>
                            );
                          })}
                        </>
                      );
                    })()}
                  </svg>
                  <div className="dicom-dual" style={{ border: '1px solid var(--line)' }}>
                    <div className="dicom-pane">
                      <div className="dicom-pane-head">
                        <span className="dicom-pane-title">UN-TILTED MOTOR (0°)</span>
                        <span className="dicom-pane-tech">gCNR {motorResult.baseline_gcnr}</span>
                      </div>
                      <div className="dicom-viewport-wrap" style={{ minHeight: 240 }}>
                        <img
                          src={motorResult.baseline_bmode_png}
                          alt="Baseline tilt"
                          style={{ maxWidth: 280, width: '100%', border: '1px solid #1b1f26' }}
                        />
                      </div>
                    </div>
                    <div className="dicom-pane">
                      <div className="dicom-pane-head">
                        <span className="dicom-pane-title">
                          MOTOR-LOCKED ({motorResult.optimal_motor_tilt_deg >= 0 ? '+' : ''}
                          {motorResult.optimal_motor_tilt_deg}°)
                        </span>
                        <span className="dicom-pane-tech" style={{ color: 'var(--belt)' }}>
                          gCNR {motorResult.optimal_gcnr}
                        </span>
                      </div>
                      <div className="dicom-viewport-wrap" style={{ minHeight: 240 }}>
                        <img
                          src={motorResult.optimal_bmode_png}
                          alt="Optimal tilt"
                          style={{ maxWidth: 280, width: '100%', border: '1px solid #1b1f26' }}
                        />
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* BOTTOM CLINICAL TELEMETRY FOOTER */}
          <div className="telemetry-footer">
            <span>
              <strong style={{ color: 'var(--fg-0)' }}>{result?.phantom.name ?? 'Ready'}</strong>
              {result ? ` — ${result.phantom.description}` : ''}
            </span>
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: 10.5, color: 'var(--fg-2)', whiteSpace: 'nowrap' }}>
              {result ? `${result.phantom.n_scatterers.toLocaleString()} SCAT · ${result.total_runtime_s}s` : ''}
            </span>
          </div>
        </section>

        {/* RIGHT: FLAT INSTRUMENT CONTROL RAIL */}
        <aside className="instrument-rail">
          <div className="rail-section">
            <div className="rail-heading">BELT ARCHITECTURE</div>
            <div className="param-list">
              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Active Pods
                    <HelpTip text="Number of ultrasound transducer pods distributed along the belt. More pods fill rib shadows and side walls." />
                  </span>
                  <span className="param-val">{nPods}</span>
                </div>
                <input type="range" min={1} max={9} step={2} value={nPods} onChange={(e) => setNPods(Number(e.target.value))} />
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Wrap Arc
                    <HelpTip text="Angular span of the belt around the chest or abdomen. Wider arcs give stronger oblique views around ribs." />
                  </span>
                  <span className="param-val">{arcSpan}°</span>
                </div>
                <input type="range" min={20} max={130} step={4} value={arcSpan} onChange={(e) => setArcSpan(Number(e.target.value))} />
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Frequency (fc)
                    <HelpTip text="Center acoustic frequency. 2–3 MHz penetrates deep into heart/abdomen; higher MHz sharpens shallow structures." />
                  </span>
                  <span className="param-val">{fcMhz.toFixed(1)} MHz</span>
                </div>
                <input type="range" min={1.5} max={7.5} step={0.25} value={fcMhz} onChange={(e) => setFcMhz(Number(e.target.value))} />
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Elements / Pod
                    <HelpTip text="Number of piezoelectric crystals in each pod (active channels per module)." />
                  </span>
                  <span className="param-val">{nelements} ch</span>
                </div>
                <input type="range" min={24} max={64} step={8} value={nelements} onChange={(e) => setNelements(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="rail-section">
            <div className="rail-heading">ACOUSTIC TRANSMIT</div>
            <div className="param-list">
              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Sequence
                    <HelpTip text="Diverging waves give wide FOV from compact pods; Plane-Wave (CPWC) gives high frame-rate compounding; Single Focused matches legacy single-beam mode." />
                  </span>
                </div>
                <select value={sequence} onChange={(e) => setSequence(e.target.value as typeof sequence)}>
                  <option value="diverging">Diverging Wave (Wide FOV)</option>
                  <option value="cpwc">Plane-Wave Compound (CPWC)</option>
                  <option value="focused_scan">Multi-Line Focused Scan</option>
                  <option value="single_focused">Single Focused Shot</option>
                </select>
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    TX Angles / Pod
                    <HelpTip text="Number of steered transmit firings coherently compounded per pod." />
                  </span>
                  <span className="param-val">{nAngles}</span>
                </div>
                <input type="range" min={1} max={13} step={2} value={nAngles} onChange={(e) => setNAngles(Number(e.target.value))} />
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Dynamic Range
                    <HelpTip text="Logarithmic grayscale compression window in dB (standard clinical B-mode is 45–55 dB)." />
                  </span>
                  <span className="param-val">{dynamicRange} dB</span>
                </div>
                <input type="range" min={30} max={70} step={2} value={dynamicRange} onChange={(e) => setDynamicRange(Number(e.target.value))} />
              </div>
            </div>
          </div>

          <div className="rail-section">
            <div className="rail-heading">FUSION & TOLERANCE</div>
            <div className="param-list">
              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Multi-Pod Fusion
                    <HelpTip text="Adaptive Window rejects rib-shadowed pods automatically; RMS averages all angles; Phase-Coherent requires sub-mm rigid alignment." />
                  </span>
                </div>
                <select value={fusionMode} onChange={(e) => setFusionMode(e.target.value as typeof fusionMode)}>
                  <option value="weighted_snr">Adaptive Acoustic-Window</option>
                  <option value="incoherent_rms">Spatial Compounding (RMS)</option>
                  <option value="coherent">Phase-Coherent Aperture</option>
                </select>
              </div>

              <div className="param-item">
                <div className="param-head">
                  <span className="param-label-wrap">
                    Pose Jitter
                    <HelpTip text="Simulates real mechanical belt flex or skin-coupling registration error (mm) to stress-test fusion robustness." />
                  </span>
                  <span className="param-val">±{poseJitterMm.toFixed(1)} mm</span>
                </div>
                <input type="range" min={0} max={2.0} step={0.1} value={poseJitterMm} onChange={(e) => setPoseJitterMm(Number(e.target.value))} />
              </div>

              <label className="check-row">
                <span className="param-label-wrap">
                  Rib / Gas Occluders
                  <HelpTip text="Enables realistic cortical bone / bowel gas attenuation shadows." />
                </span>
                <input type="checkbox" checked={enableRibs} onChange={(e) => setEnableRibs(e.target.checked)} />
              </label>

              <label className="check-row">
                <span className="param-label-wrap">
                  Hybrid Multi-Freq Belt
                  <HelpTip text="Assigns lower frequency to outer flank pods for deeper reach and higher frequency to center pods for fine detail." />
                </span>
                <input type="checkbox" checked={heteroFreq} onChange={(e) => setHeteroFreq(e.target.checked)} />
              </label>
            </div>
          </div>

          <div className="rail-section">
            <div className="rail-heading">DISPLAY OVERLAYS</div>
            <div className="param-list">
              <label className="check-row">
                <span className="param-label-wrap">
                  Auto 360° Wall Contour
                  <HelpTip text="Displays the automated 72-spoke boundary detector (teal = Belt, coral = Handheld). Gaps indicate wall dropout." />
                </span>
                <input type="checkbox" checked={showSeg} onChange={(e) => setShowSeg(e.target.checked)} />
              </label>
              <label className="check-row">
                <span>Ground-Truth Border</span>
                <input type="checkbox" checked={showGt} onChange={(e) => setShowGt(e.target.checked)} />
              </label>
              <label className="check-row">
                <span>Rib / Gas Outlines</span>
                <input type="checkbox" checked={showOcc} onChange={(e) => setShowOcc(e.target.checked)} />
              </label>
            </div>
          </div>

          <div className="rail-actions">
            <button className="btn-acquire" disabled={loading} onClick={() => runSimulation()}>
              {loading ? <><span className="spinner" /> ACQUIRING...</> : 'ACQUIRE'}
            </button>
            <button className="btn-secondary" disabled={motorLoading} onClick={runMotorSweep}>
              {motorLoading ? <><span className="spinner" /> SWEEPING...</> : 'AUTO-AIM MOTOR SWEEP'}
            </button>
          </div>
        </aside>
      </div>
    </>
  );
};
