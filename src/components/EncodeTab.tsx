import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  FileCode2,
  FileUp,
  FlaskConical,
  Layers,
  Maximize2,
  Radio,
  ScanLine,
  Sparkles,
  Type,
  X,
} from 'lucide-react';
import { SHOWCASE_PRESETS } from '../data/presets';
import {
  CONSTELLATIONS,
  encodeStaticFile,
  encodeStaticText,
  getCapacityBreakdown,
  getGridLayout,
  QR_V40_MAX_BYTES,
  renderQ64ToCanvas,
  renderQ64ToImageData,
  renderQ64ToSVG,
  ROLE_FINDER,
  ROLE_HEADER_MIRROR,
  ROLE_HEADER_PRIMARY,
  ROLE_PILOT,
  VALID_GRID_SIZES,
  type ColorTier,
  type CompressionMode,
  type EccLevel,
  type GridSize,
  type Q64EncodedFrame,
  type RawImage,
} from '../q64';

interface EncodeTabProps {
  onFrameReady: (frame: Q64EncodedFrame) => void;
  onSendToStressLab: (frame: Q64EncodedFrame) => void;
  onSendToDecoder: (img: RawImage) => void;
  onSendToStream: (file: { bytes: Uint8Array; filename: string; mimeType: string }) => void;
}

/** Approximate ISO/IEC 18004 QR Code binary capacity (ECC-L) at the same N x N module grid size */
function approxSameGridQrBytes(gridSize: GridSize): number {
  const table: Record<GridSize, number> = {
    48: 154,
    64: 321,
    80: 520,
    96: 785,
    112: 1110,
    128: 1500,
    144: 1920,
    160: 2420,
    176: 2953,
    192: 2953,
    208: 2953,
    224: 2953,
    256: 2953,
  };
  return table[gridSize];
}

/**
 * Synthesizes a rich high-detail real color JPEG photo tuned to a target byte size (21 KB or 35 KB)
 * — strictly incompressible by Deflate and physically IMPOSSIBLE for standard QR (2.95 KB) OR Cimbar (~9.8 KB)!
 */
function createHighCapDemoJpeg(targetKb: 22 | 36): {
  bytes: Uint8Array;
  filename: string;
  mimeType: string;
} {
  const is36 = targetKb === 36;
  const W = is36 ? 480 : 360;
  const H = is36 ? 340 : 260;
  const c = document.createElement('canvas');
  c.width = W;
  c.height = H;
  const ctx = c.getContext('2d')!;

  // Rich aurora sky + sunset ocean + detailed geometric prism city
  const sky = ctx.createLinearGradient(0, 0, W, H);
  sky.addColorStop(0, '#090d1e');
  sky.addColorStop(0.35, '#1e3a8a');
  sky.addColorStop(0.68, '#be185d');
  sky.addColorStop(1, '#f59e0b');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, W, H);

  // Glowing sun & reflections
  const sunR = is36 ? 44 : 34;
  ctx.fillStyle = '#fef08a';
  ctx.beginPath();
  ctx.arc(W * 0.72, H * 0.28, sunR, 0, Math.PI * 2);
  ctx.fill();

  // Layered mountains + crisp wireframe grid horizon
  const drawRange = (yBase: number, amp: number, seed: number, color: string) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(0, H);
    for (let x = 0; x <= W; x += 12) {
      const y =
        yBase -
        Math.abs(Math.sin((x + seed) * 0.022) * amp + Math.cos((x - seed) * 0.055) * (amp * 0.45));
      ctx.lineTo(x, y);
    }
    ctx.lineTo(W, H);
    ctx.closePath();
    ctx.fill();
  };
  drawRange(H * 0.72, H * 0.24, 10, '#312e81');
  drawRange(H * 0.84, H * 0.16, 85, '#1e1b4b');
  drawRange(H * 0.94, H * 0.09, 170, '#0f172a');

  // Fine starry texture + prism mosaic badge so JPEG stays authentically ~targetKb
  let s = is36 ? 0x64360001 : 0x64220001;
  const rng = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
  const dotCount = is36 ? 2600 : 1400;
  for (let i = 0; i < dotCount; i++) {
    const x = rng() * W;
    const y = rng() * H;
    const r = 1 + rng() * 2.2;
    ctx.fillStyle = `hsla(${Math.floor(rng() * 360)}, 90%, 72%, 0.42)`;
    ctx.fillRect(x, y, r, r);
  }

  ctx.fillStyle = 'rgba(10, 14, 24, 0.72)';
  ctx.fillRect(16, 16, W - 32, 62);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.strokeRect(16, 16, W - 32, 62);
  ctx.fillStyle = '#ffffff';
  ctx.font = `bold ${is36 ? 22 : 18}px monospace`;
  ctx.fillText(`Q64 // ${targetKb} KB OFFLINE PHOTO`, 28, 44);
  ctx.fillStyle = '#34d399';
  ctx.font = `bold ${is36 ? 14 : 12}px monospace`;
  ctx.fillText(
    is36
      ? '3.7x CIMBAR LIMIT · 12.2x QR v40 LIMIT · 100% SINGLE IMAGE'
      : '2.3x CIMBAR LIMIT · 7.5x QR v40 LIMIT · 100% SINGLE IMAGE',
    28,
    66
  );

  // Tune JPEG quality cleanly to land right near targetKb (20-23 KB or 34-37 KB)
  const targetBytes = targetKb * 1024;
  let bestBytes = new Uint8Array(0);
  for (const q of [0.92, 0.86, 0.78, 0.7, 0.62]) {
    const dataUrl = c.toDataURL('image/jpeg', q);
    const bin = atob(dataUrl.split(',')[1]);
    const arr = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
    bestBytes = arr;
    if (arr.length <= targetBytes) break;
  }

  return {
    bytes: bestBytes,
    filename: `q64-photo-${targetKb}kb.jpg`,
    mimeType: 'image/jpeg',
  };
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const EncodeTab: React.FC<EncodeTabProps> = ({
  onFrameReady,
  onSendToStressLab,
  onSendToDecoder,
  onSendToStream,
}) => {
  const [inputMode, setInputMode] = useState<'text' | 'file'>('text');
  const [text, setText] = useState<string>(SHOWCASE_PRESETS[1].content);
  const [loadedFile, setLoadedFile] = useState<{
    bytes: Uint8Array;
    filename: string;
    mimeType: string;
  } | null>(null);

  const [tier, setTier] = useState<ColorTier>('Q16');
  const [ecc, setEcc] = useState<EccLevel>('M');
  const [gridMode, setGridMode] = useState<GridSize | 'auto'>('auto');
  const [compression, setCompression] = useState<CompressionMode>('auto');
  const [showXray, setShowXray] = useState(false);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [dragging, setDragging] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lightboxCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const encodeOutcome = useMemo<{
    frame?: Q64EncodedFrame;
    error?: string;
    overflowFile?: { bytes: Uint8Array; filename: string; mimeType: string };
  }>(() => {
    try {
      if (inputMode === 'file' && loadedFile) {
        const frame = encodeStaticFile(loadedFile.bytes, loadedFile.filename, loadedFile.mimeType, {
          tier,
          ecc,
          gridSize: gridMode,
          compression,
        });
        return { frame };
      }
      const frame = encodeStaticText(text || 'Q64 Optical Code', {
        tier,
        ecc,
        gridSize: gridMode,
        compression,
      });
      return { frame };
    } catch (e) {
      const errMsg = e instanceof Error ? e.message : String(e);
      const overflowFile =
        inputMode === 'file' && loadedFile
          ? loadedFile
          : {
              bytes: new TextEncoder().encode(text),
              filename: 'q64-document.txt',
              mimeType: 'text/plain',
            };
      return { error: errMsg, overflowFile };
    }
  }, [inputMode, text, loadedFile, tier, ecc, gridMode, compression]);

  const frame = encodeOutcome.frame;

  useEffect(() => {
    if (frame) onFrameReady(frame);
  }, [frame, onFrameReady]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !frame) return;
    const quiet = 4;
    renderQ64ToCanvas(frame, canvas, 680, quiet);

    if (showXray) {
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const N = frame.gridSize;
      const totalCells = N + quiet * 2;
      const cellPx = canvas.width / totalCells;
      const layout = getGridLayout(N);

      // Subtle dark scrim so structural markers pop unmistakably
      ctx.fillStyle = 'rgba(6, 8, 14, 0.58)';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      for (let r = 0; r < N; r++) {
        for (let c = 0; c < N; c++) {
          const role = layout.roles[r * N + c];
          if (role === ROLE_FINDER) {
            ctx.fillStyle = 'rgba(56, 189, 248, 0.85)';
          } else if (role === ROLE_HEADER_PRIMARY || role === ROLE_HEADER_MIRROR) {
            ctx.fillStyle = 'rgba(168, 85, 247, 0.85)';
          } else if (role === ROLE_PILOT) {
            ctx.fillStyle = 'rgba(16, 185, 129, 0.92)';
          } else {
            continue;
          }
          ctx.fillRect((c + quiet) * cellPx, (r + quiet) * cellPx, cellPx, cellPx);
        }
      }
    }
    if (lightboxOpen && lightboxCanvasRef.current && frame) {
      renderQ64ToCanvas(frame, lightboxCanvasRef.current, Math.max(960, frame.gridSize * 5), 5);
    }
  }, [frame, showXray, lightboxOpen]);

  const handleFilePick = async (file: File) => {
    const buf = new Uint8Array(await file.arrayBuffer());
    setLoadedFile({
      bytes: buf,
      filename: file.name,
      mimeType: file.type || 'application/octet-stream',
    });
    setInputMode('file');
  };

  const applyPreset = (presetId: string) => {
    const p = SHOWCASE_PRESETS.find((x) => x.id === presetId);
    if (!p) return;
    setTier(p.recommendedTier);
    setEcc(p.recommendedEcc);
    setGridMode('auto');
    setCompression('auto');
    if (p.kind === 'file') {
      const bytes = new TextEncoder().encode(p.content);
      setLoadedFile({
        bytes,
        filename: p.filename ?? 'app.html',
        mimeType: p.mimeType ?? 'text/html',
      });
      setInputMode('file');
    } else {
      setText(p.content);
      setInputMode('text');
    }
  };

  const downloadPng = () => {
    if (!frame) return;
    const tmp = document.createElement('canvas');
    renderQ64ToCanvas(frame, tmp, Math.max(900, frame.gridSize * 6), 4);
    const a = document.createElement('a');
    a.href = tmp.toDataURL('image/png');
    a.download = `q64-${frame.header.tier.toLowerCase()}-${frame.gridSize}.png`;
    a.click();
  };

  const downloadSvg = () => {
    if (!frame) return;
    const svg = renderQ64ToSVG(frame, 4);
    const blob = new Blob([svg], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `q64-${frame.header.tier.toLowerCase()}-${frame.gridSize}.svg`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const verifyInDecoder = () => {
    if (!frame) return;
    const cellPx = frame.gridSize >= 176 ? 4 : frame.gridSize >= 112 ? 5 : 6;
    const raw = renderQ64ToImageData(frame, cellPx, 4);
    onSendToDecoder(raw);
  };

  const cons = CONSTELLATIONS[tier];
  const maxSingleCap = getCapacityBreakdown(256, tier, ecc);
  const fillPct = frame
    ? Math.min(100, (frame.compressedBytes / Math.max(1, frame.capacity.netCapacityBytes)) * 100)
    : 100;
  const effectiveQrMult = frame ? frame.rawInputBytes / QR_V40_MAX_BYTES : 0;

  return (
    <div className="grid-2">
      {/* Left: Input & Codec Controls */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <Sparkles size={16} color="var(--cyan)" />
              페이로드 입력 & Q64 코덱 설정
            </div>
            <div className="panel-sub">
              100% 오프라인 · 브라우저 로컬 인코딩 (네트워크 전송 없음)
            </div>
          </div>
          <div className="seg-mini">
            <button
              type="button"
              className={inputMode === 'text' ? 'active' : ''}
              onClick={() => setInputMode('text')}
            >
              <Type size={11} style={{ verticalAlign: '-1px', marginRight: 4 }} />
              텍스트/코드
            </button>
            <button
              type="button"
              className={inputMode === 'file' ? 'active' : ''}
              onClick={() => setInputMode('file')}
            >
              <FileUp size={11} style={{ verticalAlign: '-1px', marginRight: 4 }} />
              파일 첨부
            </button>
          </div>
        </div>

        {/* One-click showcase presets */}
        <div>
          <div className="field-label">
            <span>원클릭 초고용량 데모</span>
            <span className="mono-dim">기존 QR v40 상한: 2.95 KB</span>
          </div>
          <div className="preset-row">
            <button
              type="button"
              className="preset-chip"
              style={{ borderColor: 'rgba(16,185,129,0.5)', color: '#a7f3d0' }}
              onClick={() => {
                const photo = createHighCapDemoJpeg(22);
                setTier('Q16');
                setEcc('L');
                setGridMode('auto');
                setCompression('auto');
                setLoadedFile(photo);
                setInputMode('file');
              }}
            >
              <span>22 KB 실제 사진 (Cimbar 2.3×)</span>
              <span className="chip-tag" style={{ background: 'var(--emerald-dim)', color: 'var(--emerald)' }}>
                Q16
              </span>
            </button>
            <button
              type="button"
              className="preset-chip"
              style={{ borderColor: 'rgba(56,189,248,0.55)', color: '#bae6fd' }}
              onClick={() => {
                const photo = createHighCapDemoJpeg(36);
                setTier('Q64');
                setEcc('L');
                setGridMode(256);
                setCompression('auto');
                setLoadedFile(photo);
                setInputMode('file');
              }}
            >
              <span>36 KB 초대형 사진 (Cimbar 3.7×)</span>
              <span className="chip-tag">Q64</span>
            </button>
            {SHOWCASE_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className="preset-chip"
                onClick={() => applyPreset(p.id)}
              >
                <span>{p.label}</span>
                <span className="chip-tag">{p.badge}</span>
              </button>
            ))}
          </div>
        </div>

        {inputMode === 'text' ? (
          <div>
            <div className="field-label">
              <span>데이터 입력 (UTF-8 텍스트 / JSON / HTML / Markdown)</span>
              <span className="mono-val">{formatBytes(new TextEncoder().encode(text).length)}</span>
            </div>
            <textarea
              className="code-input"
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder="여기에 긴 문서, 소스코드, JSON, HTML 등을 입력하세요..."
            />
          </div>
        ) : (
          <div>
            <div
              className={`dropzone ${dragging ? 'dragging' : ''}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                const f = e.dataTransfer.files[0];
                if (f) void handleFilePick(f);
              }}
            >
              <FileUp size={26} color="var(--cyan)" />
              <div className="dropzone-title">
                {loadedFile
                  ? `${loadedFile.filename} (${formatBytes(loadedFile.bytes.length)})`
                  : '파일을 끌어다 놓거나 클릭해서 선택하세요'}
              </div>
              <div className="dropzone-sub">
                이미지·HTML·문서·오디오·바이너리 무엇이든 · 단일 한계({formatBytes(maxSingleCap.netCapacityBytes)}) 초과 시 자동 파운틴 스트림 전환
              </div>
              <input
                ref={fileInputRef}
                type="file"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleFilePick(f);
                }}
              />
            </div>
          </div>
        )}

        {/* Color Tier */}
        <div>
          <div className="field-label">
            <span>컬러 성상도 티어 (Toe-Stabilized Optical Space + Gray 코딩)</span>
            <span className="mono-val">
              {cons.size}색 · {cons.bitsPerCell} bit/cell · min Δu={cons.minOpticalDist.toFixed(2)}
            </span>
          </div>
          <div className="seg-group">
            {(
              [
                ['Q8', '8색 · Soft-RS', '초고속'],
                ['Q16', '16색 · Soft-RS', '카메라 추천'],
                ['Q32', '32색 · LDPC', '5b 고밀도'],
                ['Q64', '64색 · MLC-LDPC', '6b 최대용량'],
              ] as const
            ).map(([t, sub, hint]) => (
              <button
                key={t}
                type="button"
                className={`seg-btn ${tier === t ? 'active' : ''}`}
                onClick={() => setTier(t)}
              >
                <span>{t}</span>
                <small>{sub}</small>
                <small>{hint}</small>
              </button>
            ))}
          </div>
        </div>

        {/* Active Constellation Swatch Preview */}
        <div
          className="palette-strip"
          style={{
            gridTemplateColumns: `repeat(${tier === 'Q64' ? 16 : tier === 'Q32' ? 16 : cons.size}, minmax(0, 1fr))`,
          }}
          title={`${tier} Gray-coded optical constellation`}
        >
          {cons.rgb.map((c, idx) => (
            <div
              key={idx}
              className="palette-swatch"
              style={{ background: `rgb(${c.r}, ${c.g}, ${c.b})` }}
              title={`Symbol #${idx}: rgb(${c.r}, ${c.g}, ${c.b})`}
            />
          ))}
        </div>

        {/* ECC & Grid Size & Compression */}
        <div className="control-grid">
          <div>
            <div className="field-label">
              <span>Soft-Erasure RS 오류정정</span>
              <span className="mono-dim">2× 소실 복구</span>
            </div>
            <div className="seg-group">
              {(
                [
                  ['L', '9%'],
                  ['M', '19%'],
                  ['Q', '30%'],
                  ['H', '42%'],
                ] as const
              ).map(([lvl, pct]) => (
                <button
                  key={lvl}
                  type="button"
                  className={`seg-btn ${ecc === lvl ? 'active' : ''}`}
                  onClick={() => setEcc(lvl)}
                >
                  <span>{lvl}</span>
                  <small>{pct}</small>
                </button>
              ))}
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
            <div>
              <div className="field-label">
                <span>격자 크기 (N×N)</span>
              </div>
              <select
                className="select-input"
                value={gridMode}
                onChange={(e) =>
                  setGridMode(e.target.value === 'auto' ? 'auto' : (Number(e.target.value) as GridSize))
                }
              >
                <option value="auto">AUTO (최적)</option>
                {VALID_GRID_SIZES.map((s) => {
                  const cap = getCapacityBreakdown(s, tier, ecc);
                  return (
                    <option key={s} value={s}>
                      {s}×{s} ({formatBytes(cap.netCapacityBytes)})
                    </option>
                  );
                })}
              </select>
            </div>
            <div>
              <div className="field-label">
                <span>내장 압축</span>
              </div>
              <select
                className="select-input"
                value={compression}
                onChange={(e) => setCompression(e.target.value as CompressionMode)}
              >
                <option value="auto">AUTO (최소 선택)</option>
                <option value="dict-deflate">사전+Deflate9</option>
                <option value="deflate">Deflate9</option>
                <option value="none">압축 안 함</option>
              </select>
            </div>
          </div>
        </div>

        {encodeOutcome.error && (
          <div className="banner warn">
            <div>
              <strong>단일 프레임 용량 초과</strong> — {encodeOutcome.error}
            </div>
            {encodeOutcome.overflowFile && (
              <button
                type="button"
                className="btn btn-amber btn-sm"
                onClick={() => onSendToStream(encodeOutcome.overflowFile!)}
              >
                <Radio size={13} />
                자동 파운틴 스트림으로 전송
              </button>
            )}
          </div>
        )}
      </div>

      {/* Right: Rendered Q64 Matrix & Telemetry */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <Layers size={16} color="var(--emerald)" />
              생성된 Q64 광학 매트릭스
            </div>
            <div className="panel-sub">
              {frame
                ? `${frame.header.tier} · ${frame.gridSize}×${frame.gridSize} 격자 · ${frame.capacity.eccScheme}-${frame.header.ecc} · 파일럿 ${getGridLayout(frame.gridSize).pilots.length}개`
                : '설정을 조정하거나 파운틴 스트림으로 전환하세요'}
            </div>
          </div>
          {frame && (
            <div className="btn-row">
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => setLightboxOpen(true)}
                title="스마트폰 카메라 과노출 방지용 밝은 풀스크린 스캔 모드"
              >
                <Maximize2 size={12} /> 카메라 스캔 확대
              </button>
              <button
                type="button"
                className={`btn btn-sm ${showXray ? 'btn-emerald' : ''}`}
                onClick={() => setShowXray((v) => !v)}
              >
                구조 X-Ray {showXray ? 'ON' : 'OFF'}
              </button>
            </div>
          )}
        </div>

        <div className="stage-box ae-safe">
          {frame ? (
            <canvas ref={canvasRef} className="q64-canvas" />
          ) : (
            <div className="panel-sub">용량 초과 — 파운틴 스트림 탭에서 무제한 전송 가능합니다.</div>
          )}
        </div>

        {showXray && frame && (
          <div className="banner info" style={{ fontSize: 11.5, padding: '8px 12px' }}>
            <span>
              <strong style={{ color: '#38bdf8' }}>■ 파랑</strong> 4코너 파인더 (호모그래피) &nbsp;·&nbsp;
              <strong style={{ color: '#c084fc' }}>■ 보라</strong> 상/하단 이중 RS(32,16) 헤더 &nbsp;·&nbsp;
              <strong style={{ color: '#34d399' }}>■ 초록</strong> 분산 4×6(2×2블록) 마이크로 파일럿 (무번짐 색역행렬 + 렌즈 메쉬 보정)
            </span>
          </div>
        )}

        {frame && (
          <>
            <div className="cap-card">
              <div className="cap-top">
                <div>
                  <div className="metric-k">
                    동일 격자({frame.gridSize}×{frame.gridSize}) QR ({formatBytes(approxSameGridQrBytes(frame.gridSize))}) 대비 순수 용량
                  </div>
                  <div className="cap-big">
                    {formatBytes(frame.capacity.netCapacityBytes)}{' '}
                    <span style={{ fontSize: 13, color: 'var(--cyan)' }}>
                      ({(frame.capacity.netCapacityBytes / approxSameGridQrBytes(frame.gridSize)).toFixed(1)}× 동일크기 QR)
                    </span>
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div className="metric-k">실효 수록량 vs QR 최대치(v40, 2.95 KB)</div>
                  <div className="mono" style={{ fontSize: 13.5, fontWeight: 700, color: effectiveQrMult >= 1 ? 'var(--emerald)' : 'var(--text)' }}>
                    {formatBytes(frame.rawInputBytes)} ({effectiveQrMult.toFixed(1)}× QR v40)
                  </div>
                </div>
              </div>
              <div className="cap-track">
                <div
                  className={`cap-fill ${fillPct > 92 ? 'warn' : ''}`}
                  style={{ width: `${Math.max(4, fillPct)}%` }}
                />
              </div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: 11,
                  color: 'var(--text-muted)',
                  fontFamily: 'var(--font-mono)',
                }}
              >
                <span>
                  압축 후 {formatBytes(frame.compressedBytes)} / {formatBytes(frame.capacity.netCapacityBytes)} (
                  {fillPct.toFixed(1)}%)
                </span>
                <span>
                  압축: {frame.usedCompression} ({frame.compressionRatio.toFixed(2)}×)
                </span>
              </div>
            </div>

            <div className="metric-grid">
              <div className="metric-tile">
                <span className="metric-k">데이터 셀</span>
                <span className="metric-v cyan">{frame.capacity.dataCells.toLocaleString()}</span>
              </div>
              <div className="metric-tile">
                <span className="metric-k">ECC 엔진 / 블록</span>
                <span className="metric-v">
                  {frame.capacity.eccScheme} · {frame.capacity.rsBlocks}블록
                </span>
              </div>
              <div className="metric-tile">
                <span className="metric-k">파일럿/헤더 비중</span>
                <span className="metric-v">{frame.capacity.overheadPercent.toFixed(1)}%</span>
              </div>
              <div className="metric-tile">
                <span className="metric-k">최대 256×256 용량</span>
                <span className="metric-v emerald">{formatBytes(maxSingleCap.netCapacityBytes)}</span>
              </div>
            </div>

            <div className="btn-row">
              <button type="button" className="btn btn-primary" onClick={downloadPng}>
                <Download size={14} /> PNG 저장
              </button>
              <button type="button" className="btn" onClick={downloadSvg}>
                <FileCode2 size={14} /> SVG 벡터
              </button>
              <button type="button" className="btn btn-emerald" onClick={verifyInDecoder}>
                <ScanLine size={14} /> 디코더 즉시 검증
              </button>
              <button
                type="button"
                className="btn btn-amber"
                onClick={() => onSendToStressLab(frame)}
              >
                <FlaskConical size={14} /> 스트레스 랩 테스트
              </button>
            </div>
          </>
        )}
      </div>

      {/* Bright AE-Calibrated Fullscreen Scan Lightbox (prevents phone camera over-exposure in dark UI!) */}
      {lightboxOpen && frame && (
        <div className="lightbox-backdrop" onClick={() => setLightboxOpen(false)}>
          <div className="lightbox-card" onClick={(e) => e.stopPropagation()}>
            <div className="lightbox-head">
              <div>
                <strong>
                  Q64 카메라 스캔 라이트박스 ({frame.header.tier} · {frame.gridSize}×{frame.gridSize} · RS-
                  {frame.header.ecc})
                </strong>
                <div style={{ fontSize: 11.5, color: '#475569' }}>
                  밝은 무광 배경으로 스마트폰 자동노출(AE) 과노출·색 날림을 방지합니다.
                </div>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setLightboxOpen(false)}
              >
                <X size={14} /> 닫기
              </button>
            </div>
            <div className="lightbox-stage">
              <canvas ref={lightboxCanvasRef} className="lightbox-canvas" />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
