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
      renderQ64ToCanvas(frame, lightboxCanvasRef.current, Math.max(760, frame.gridSize * 8), 5);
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
                ['Q8', '8색 · 3b', '인쇄/원거리'],
                ['Q16', '16색 · 4b', '카메라 실전'],
                ['Q32', '32색 · 5b', 'FCC 고밀도'],
                ['Q64', '64색 · 6b', '최대 3D QAM'],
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
                ? `${frame.header.tier} · ${frame.gridSize}×${frame.gridSize} 격자 · RS-${frame.header.ecc} · 파일럿 ${getGridLayout(frame.gridSize).pilots.length}개`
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
                  <div className="metric-k">단일 프레임 순수 용량 vs QR v40 (2.95 KB)</div>
                  <div className="cap-big">
                    {formatBytes(frame.capacity.netCapacityBytes)}{' '}
                    <span style={{ fontSize: 13, color: 'var(--cyan)' }}>
                      ({frame.capacity.vsQrV40Multiplier.toFixed(1)}× QR v40)
                    </span>
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div className="metric-k">실효 수록량 (압축 포함)</div>
                  <div className="mono" style={{ fontSize: 13.5, fontWeight: 700 }}>
                    {formatBytes(frame.rawInputBytes)} ({effectiveQrMult.toFixed(1)}× QR)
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
                <span className="metric-k">RS 블록 / 패리티</span>
                <span className="metric-v">
                  {frame.capacity.rsBlocks}블록 · {frame.capacity.rsParityPerBlock}B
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
