import React from 'react';
import type { Occluder, SegmentationData } from '../types';

interface Props {
  pngUrl: string;
  bounds: { x_min: number; x_max: number; z_min: number; z_max: number };
  cornerAnnotation: string[];
  segmentation?: SegmentationData;
  occluders?: Occluder[];
  showSegmentation: boolean;
  showGroundTruth: boolean;
  showOccluders: boolean;
  contourColor: string;
}

export const BModeOverlayCanvas: React.FC<Props> = ({
  pngUrl,
  bounds,
  cornerAnnotation,
  segmentation,
  occluders,
  showSegmentation,
  showGroundTruth,
  showOccluders,
  contourColor,
}) => {
  const w = Math.max(bounds.x_max - bounds.x_min, 1e-3);
  const h = Math.max(bounds.z_max - bounds.z_min, 1e-3);
  const mapX = (xMm: number) => ((xMm - bounds.x_min) / w) * 100;
  const mapY = (zMm: number) => ((zMm - bounds.z_min) / h) * 100;

  const gtPath =
    segmentation && segmentation.gt_x_mm.length > 0
      ? segmentation.gt_x_mm
          .map(
            (x, i) =>
              `${i === 0 ? 'M' : 'L'} ${mapX(x).toFixed(2)} ${mapY(segmentation.gt_z_mm[i]).toFixed(2)}`
          )
          .join(' ') + ' Z'
      : '';

  const detectedSegments: string[] = [];
  if (segmentation && showSegmentation) {
    let cur: string[] = [];
    const n = segmentation.detected_x_mm.length;
    for (let i = 0; i < n; i++) {
      const dx = segmentation.detected_x_mm[i];
      const dz = segmentation.detected_z_mm[i];
      if (dx !== null && dz !== null) {
        cur.push(`${cur.length === 0 ? 'M' : 'L'} ${mapX(dx).toFixed(2)} ${mapY(dz).toFixed(2)}`);
      } else if (cur.length > 1) {
        detectedSegments.push(cur.join(' '));
        cur = [];
      } else {
        cur = [];
      }
    }
    if (cur.length > 1) {
      if (segmentation.detected_x_mm[0] !== null && segmentation.detected_x_mm[n - 1] !== null) {
        cur.push(
          `L ${mapX(segmentation.detected_x_mm[0]!).toFixed(2)} ${mapY(segmentation.detected_z_mm[0]!).toFixed(2)}`
        );
      }
      detectedSegments.push(cur.join(' '));
    }
  }

  // Clinical cm depth ticks along right border
  const zMinCm = bounds.z_min / 10;
  const zMaxCm = bounds.z_max / 10;
  const ticks = [0, 0.25, 0.5, 0.75, 1.0].map((f) => (zMinCm + f * (zMaxCm - zMinCm)).toFixed(1));

  return (
    <div className="dicom-stage">
      <img src={pngUrl} alt="PyMUST B-mode" />
      <div className="dicom-corner-tl">
        {cornerAnnotation.map((line, i) => (
          <div key={i}>{line}</div>
        ))}
      </div>
      <svg className="dicom-overlay" viewBox="0 0 100 100" preserveAspectRatio="none">
        {showOccluders &&
          occluders?.map((occ, idx) => (
            <ellipse
              key={idx}
              cx={mapX(occ.cx_mm)}
              cy={mapY(occ.cz_mm)}
              rx={(occ.rx_mm / w) * 100}
              ry={(occ.rz_mm / h) * 100}
              fill="rgba(207, 161, 74, 0.08)"
              stroke="#cfa14a"
              strokeWidth="0.35"
              strokeDasharray="1.2 1.2"
            />
          ))}

        {showGroundTruth && gtPath && (
          <path
            d={gtPath}
            fill="none"
            stroke="#cfa14a"
            strokeWidth="0.45"
            strokeDasharray="1.6 1.2"
            opacity="0.78"
          />
        )}

        {showSegmentation &&
          detectedSegments.map((d, idx) => (
            <path
              key={idx}
              d={d}
              fill="none"
              stroke={contourColor}
              strokeWidth="0.85"
              strokeLinecap="round"
            />
          ))}
      </svg>

      <div className="depth-ruler">
        {ticks.map((cmVal, idx) => (
          <span key={idx} className="depth-tick">
            {cmVal}
          </span>
        ))}
      </div>
    </div>
  );
};
