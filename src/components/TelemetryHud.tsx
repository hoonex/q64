import React, { useEffect, useRef, useState } from 'react';
import {
  CONSTELLATIONS,
  PILOT_ANCHOR_RGB,
  type ColorTier,
  type DecodeTelemetry,
  type GridSize,
  type RGB,
} from '../q64';

interface TelemetryHudProps {
  telemetry: DecodeTelemetry;
  tier: ColorTier;
  gridSize: GridSize;
  compact?: boolean;
}

function rgbCss(c: RGB): string {
  return `rgb(${Math.round(c.r)}, ${Math.round(c.g)}, ${Math.round(c.b)})`;
}

/**
 * Renders an interactive Before vs. After Oklab (a*, b*) Color Constellation Scatter Plot
 * proving how Local Micro-Pilot Matrix Calibration snaps distorted optical samples back onto target states.
 */
const ConstellationPlot: React.FC<{
  telemetry: DecodeTelemetry;
  tier: ColorTier;
}> = ({ telemetry, tier }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [showRaw, setShowRaw] = useState(false);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#090c12';
    ctx.fillRect(0, 0, W, H);

    // Map Oklab a, b in [-0.36, 0.36] to canvas
    const range = 0.36;
    const toX = (a: number) => ((a + range) / (2 * range)) * (W - 28) + 14;
    const toY = (b: number) => (1 - (b + range) / (2 * range)) * (H - 28) + 14;

    // Draw subtle grid axes
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(toX(0), 10);
    ctx.lineTo(toX(0), H - 10);
    ctx.moveTo(10, toY(0));
    ctx.lineTo(W - 10, toY(0));
    ctx.stroke();

    // Draw reference rings
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    for (const r of [0.12, 0.24]) {
      ctx.beginPath();
      ctx.arc(toX(0), toY(0), (r / (2 * range)) * (W - 28), 0, Math.PI * 2);
      ctx.stroke();
    }

    const cons = CONSTELLATIONS[tier];

    // Draw target constellation rings
    for (let i = 0; i < cons.size; i++) {
      const lab = cons.oklab[i];
      const rgb = cons.rgb[i];
      const x = toX(lab.a);
      const y = toY(lab.b);
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.55)`;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // Draw observed or calibrated samples
    for (const s of telemetry.constellationSamples) {
      const pt = showRaw ? s.rawLab : s.calibratedLab;
      const targetRgb = cons.rgb[s.symbol];
      const x = toX(pt.a);
      const y = toY(pt.b);

      if (showRaw) {
        // Draw tiny drift vector to target
        const tx = toX(cons.oklab[s.symbol].a);
        const ty = toY(cons.oklab[s.symbol].b);
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(tx, ty);
        ctx.strokeStyle = 'rgba(244, 63, 94, 0.18)';
        ctx.lineWidth = 0.8;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(x, y, 2.3, 0, Math.PI * 2);
      ctx.fillStyle = showRaw
        ? 'rgba(248, 113, 113, 0.85)'
        : `rgb(${targetRgb.r}, ${targetRgb.g}, ${targetRgb.b})`;
      ctx.fill();
    }

    // Labels
    ctx.fillStyle = '#64748b';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillText('Oklab +a* (R)', W - 82, toY(0) - 4);
    ctx.fillText('+b* (Y)', toX(0) + 4, 18);
  }, [telemetry, tier, showRaw]);

  return (
    <div className="hud-card">
      <div className="hud-card-head">
        <span className="hud-title">Oklab 색 성상도 (a*, b*)</span>
        <div className="seg-mini">
          <button
            type="button"
            className={!showRaw ? 'active' : ''}
            onClick={() => setShowRaw(false)}
          >
            보정 후
          </button>
          <button
            type="button"
            className={showRaw ? 'active' : ''}
            onClick={() => setShowRaw(true)}
          >
            보정 전(왜곡)
          </button>
        </div>
      </div>
      <canvas ref={canvasRef} width={260} height={210} className="hud-canvas" />
      <p className="hud-caption">
        {showRaw
          ? '국소 파일럿 역행렬 적용 전: 조명·반사광·크로스토크로 색좌표가 밀린 상태'
          : '국소 3×4 색역행렬 + 감마 보정 후: 목표 성상도 링 중심으로 정밀 수렴'}
      </p>
    </div>
  );
};

/**
 * Renders per-cell Soft-Decision LLR Confidence Heatmap.
 * Glare spots and smudges visibly light up in amber/crimson where Soft-Erasure RS targets them!
 */
const ConfidenceHeatmap: React.FC<{
  telemetry: DecodeTelemetry;
  gridSize: GridSize;
}> = ({ telemetry, gridSize }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const N = gridSize;
    canvas.width = N;
    canvas.height = N;
    const img = ctx.createImageData(N, N);
    const map = telemetry.confidenceMap;

    for (let i = 0; i < N * N; i++) {
      const c = Math.max(0, Math.min(1, map[i]));
      let r: number;
      let g: number;
      let b: number;
      if (c > 0.65) {
        // High confidence -> crisp emerald/cyan
        const t = (c - 0.65) / 0.35;
        r = Math.round(16 * (1 - t) + 16 * t);
        g = Math.round(185 * (1 - t) + 210 * t);
        b = Math.round(129 * (1 - t) + 190 * t);
      } else if (c > 0.32) {
        // Medium -> amber
        const t = (c - 0.32) / 0.33;
        r = Math.round(245 * (1 - t) + 234 * t);
        g = Math.round(115 * (1 - t) + 179 * t);
        b = Math.round(22 * (1 - t) + 8 * t);
      } else {
        // Low confidence (Soft Erasure target!) -> crimson
        r = 244;
        g = 63;
        b = 94;
      }
      const o = i * 4;
      img.data[o] = r;
      img.data[o + 1] = g;
      img.data[o + 2] = b;
      img.data[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [telemetry, gridSize]);

  return (
    <div className="hud-card">
      <div className="hud-card-head">
        <span className="hud-title">Soft-LLR 신뢰도 히트맵</span>
        <span className="hud-badge">평균 {(telemetry.avgConfidence * 100).toFixed(1)}%</span>
      </div>
      <div className="heatmap-wrap">
        <canvas ref={canvasRef} className="heatmap-canvas" />
      </div>
      <p className="hud-caption">
        <span className="dot-inline emerald" /> 고신뢰 &nbsp;
        <span className="dot-inline amber" /> 경계 &nbsp;
        <span className="dot-inline crimson" /> 반사광·얼룩 (Soft-Erasure 자동 마킹)
      </p>
    </div>
  );
};

export const TelemetryHud: React.FC<TelemetryHudProps> = ({
  telemetry,
  tier,
  gridSize,
  compact = false,
}) => {
  // Pick a representative healthy pilot (prefer one near top-left where glare hits!)
  const samplePilot =
    telemetry.pilotSamples.find((p) => p.healthy && p.observedRgb.length === 6) ??
    telemetry.pilotSamples[0];

  const anchorLabels = ['K', 'W', 'G50', 'R', 'G', 'B'];

  return (
    <div className="telemetry-hud">
      <div className="stat-strip">
        <div className="stat-pill">
          <span className="stat-label">디코드 시간</span>
          <span className="stat-val">{telemetry.decodeMs.toFixed(1)} ms</span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">파일럿 정상</span>
          <span className="stat-val">
            {telemetry.pilotsHealthy}/{telemetry.pilotsTotal}
          </span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">{telemetry.eccScheme} 블록 / 복구</span>
          <span className="stat-val">
            {telemetry.rsBlocksRecovered}/{telemetry.rsBlocksTotal} · {telemetry.rsErrorsCorrected}
            {telemetry.eccScheme === 'Soft-RS' ? 'B' : 'bit'}
          </span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">
            {telemetry.eccScheme === 'Soft-RS' ? 'Soft-Erasure / 보정' : 'LDPC 반복 / 보정'}
          </span>
          <span className={`stat-val ${telemetry.softErasureTriggered || telemetry.adaptiveEqualizerUsed || telemetry.ldpcIterations > 0 ? 'accent' : ''}`}>
            {telemetry.eccScheme === 'Soft-RS'
              ? `${telemetry.rsErasuresCorrected}B`
              : `${telemetry.ldpcIterations} iter${telemetry.msbPlaneLocked ? ' · MSB✓' : ''}`}
            {telemetry.adaptiveEqualizerUsed ? ' · EQ' : ''}
            {telemetry.deconvolutionUsed ? ' · 2D' : ''}
            {telemetry.temporalFramesFused > 1 ? ` · ${telemetry.temporalFramesFused}F` : ''}
          </span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">회전 / 헤더</span>
          <span className="stat-val">
            {telemetry.rotationDeg}° · {telemetry.headerSource === 'primary' ? '상단' : '하단백업'}
          </span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">CRC-32 무결성</span>
          <span className={`stat-val ${telemetry.crcValid ? 'ok' : 'err'}`}>
            {telemetry.crcValid ? 'VERIFIED' : 'FAIL'}
          </span>
        </div>
      </div>

      {samplePilot && samplePilot.observedRgb.length === 6 && (
        <div className="pilot-proof">
          <div className="pilot-proof-head">
            <span>국소 마이크로 파일럿 색역행렬 복원 실증 (패치 #{0})</span>
            <span className="mono-dim">
              Δx={samplePilot.shiftX.toFixed(2)}, Δy={samplePilot.shiftY.toFixed(2)} cell
            </span>
          </div>
          <div className="pilot-rows">
            <div className="pilot-row">
              <span className="pilot-tag">원본 기준</span>
              <div className="swatch-row">
                {PILOT_ANCHOR_RGB.map((c, idx) => (
                  <div key={idx} className="swatch-item">
                    <span className="swatch-box" style={{ background: rgbCss(c) }} />
                    <span>{anchorLabels[idx]}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="pilot-row">
              <span className="pilot-tag warn">관측(왜곡)</span>
              <div className="swatch-row">
                {samplePilot.observedRgb.map((c, idx) => (
                  <div key={idx} className="swatch-item">
                    <span className="swatch-box" style={{ background: rgbCss(c) }} />
                    <span>{Math.round(c.r)},{Math.round(c.g)},{Math.round(c.b)}</span>
                  </div>
                ))}
              </div>
            </div>
            <div className="pilot-row">
              <span className="pilot-tag ok">역행렬 복원</span>
              <div className="swatch-row">
                {samplePilot.calibratedRgb.map((c, idx) => (
                  <div key={idx} className="swatch-item">
                    <span className="swatch-box" style={{ background: rgbCss(c) }} />
                    <span>{c.r},{c.g},{c.b}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {!compact && (
        <div className="hud-grid-2">
          <ConstellationPlot telemetry={telemetry} tier={tier} />
          <ConfidenceHeatmap telemetry={telemetry} gridSize={gridSize} />
        </div>
      )}
    </div>
  );
};
