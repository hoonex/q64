import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Download,
  FileUp,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Zap,
} from 'lucide-react';
import { createDemoFountainPayload } from '../data/presets';
import {
  applyOpticalChannelStress,
  decodeQ64ImageData,
  encodeFountainFrame,
  FountainDecoder,
  FountainEncoder,
  getCapacityBreakdown,
  renderQ64ToCanvas,
  renderQ64ToImageData,
  STRESS_PRESETS,
  type ColorTier,
  type EccLevel,
  type FountainDecodeStatus,
  type GridSize,
} from '../q64';

interface StreamTabProps {
  incomingFile: { bytes: Uint8Array; filename: string; mimeType: string } | null;
  onConsumeIncoming: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const StreamTab: React.FC<StreamTabProps> = ({ incomingFile, onConsumeIncoming }) => {
  const [payload, setPayload] = useState<{
    bytes: Uint8Array;
    filename: string;
    mimeType: string;
  }>(() => createDemoFountainPayload(48));

  const [tier, setTier] = useState<ColorTier>('Q32');
  const [ecc, setEcc] = useState<EccLevel>('M');
  const [gridSize, setGridSize] = useState<GridSize>(96);
  const [fps, setFps] = useState<number>(8);
  const [playing, setPlaying] = useState<boolean>(true);
  const [packetIdx, setPacketIdx] = useState<number>(0);

  // Built-in Virtual Air-Gap Optical Receiver Simulator
  const [simRxEnabled, setSimRxEnabled] = useState<boolean>(false);
  const [dropRatePct, setDropRatePct] = useState<number>(40);
  const [simOpticalNoise, setSimOpticalNoise] = useState<boolean>(false);
  const [rxStatus, setRxStatus] = useState<FountainDecodeStatus | null>(null);
  const [rxDroppedCount, setRxDroppedCount] = useState<number>(0);
  const [rxLastPacketMeta, setRxLastPacketMeta] = useState<string>('대기 중');

  const txCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const rxDecoderRef = useRef<FountainDecoder | null>(null);
  const rxStartTimeRef = useRef<number>(0);
  const [rxElapsedSec, setRxElapsedSec] = useState<number>(0);

  useEffect(() => {
    if (incomingFile) {
      setPayload(incomingFile);
      setPacketIdx(0);
      rxDecoderRef.current = null;
      setRxStatus(null);
      setRxDroppedCount(0);
      onConsumeIncoming();
    }
  }, [incomingFile, onConsumeIncoming]);

  const capacity = useMemo(() => getCapacityBreakdown(gridSize, tier, ecc), [gridSize, tier, ecc]);

  const encoder = useMemo(() => {
    return new FountainEncoder(payload.bytes, capacity.netCapacityBytes);
  }, [payload, capacity.netCapacityBytes]);

  useEffect(() => {
    rxDecoderRef.current = null;
    setRxStatus(null);
    setRxDroppedCount(0);
    setPacketIdx(0);
  }, [encoder]);

  // Animated Q64 Fountain TX loop + optional live Virtual Air-Gap RX pipeline!
  useEffect(() => {
    if (!playing) return;
    const intervalMs = Math.max(60, Math.round(1000 / fps));
    const timer = window.setInterval(() => {
      setPacketIdx((prev) => (prev + 1) & 0xffff);
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [playing, fps]);

  // Render current droplet & feed into Virtual Air-Gap RX if active
  useEffect(() => {
    const frame = encodeFountainFrame(encoder, packetIdx, { tier, ecc, gridSize });
    if (txCanvasRef.current) {
      renderQ64ToCanvas(frame, txCanvasRef.current, 560, 4);
    }

    if (simRxEnabled && (!rxStatus || !rxStatus.complete)) {
      // Simulate real-world camera frame drop
      if (Math.random() * 100 < dropRatePct) {
        setRxDroppedCount((d) => d + 1);
        setRxLastPacketMeta(`#${packetIdx} 드랍됨 (카메라 흔들림/누락 시뮬레이션)`);
        return;
      }

      // Actually rasterize -> optional optical channel stress -> real vision decode -> GF(256) Gaussian elimination!
      let img = renderQ64ToImageData(frame, 4, 4);
      if (simOpticalNoise) {
        const phonePreset = STRESS_PRESETS.find((p) => p.id === 'phone-screen')!;
        img = applyOpticalChannelStress(img, phonePreset.params, packetIdx + 17);
      }

      const decoded = decodeQ64ImageData(img);
      if (decoded.ok && decoded.payload?.kind === 'fountain-packet') {
        const pkt = decoded.payload;
        if (!rxDecoderRef.current) {
          rxStartTimeRef.current = performance.now();
          rxDecoderRef.current = new FountainDecoder({
            streamId: pkt.streamId,
            totalChunks: pkt.totalChunks,
            chunkSize: pkt.chunkSize,
            totalFileBytes: pkt.totalFileBytes,
            fileCrc16: pkt.fileCrc16,
          });
        }
        const st = rxDecoderRef.current.addPacket(pkt);
        setRxStatus(st);
        setRxElapsedSec((performance.now() - rxStartTimeRef.current) / 1000);
        setRxLastPacketMeta(
          `#${pkt.packetIndex} ${pkt.packetIndex < pkt.totalChunks ? '원본 블록' : 'RLNC 혼합 방울'} 수신 OK (${decoded.telemetry?.decodeMs.toFixed(0)}ms)`
        );
      } else {
        setRxDroppedCount((d) => d + 1);
        setRxLastPacketMeta(`#${packetIdx} 노이즈 손상 → 파운틴이 자동 무시하고 다음 방울 수신`);
      }
    }
  }, [encoder, packetIdx, tier, ecc, gridSize, simRxEnabled, dropRatePct, simOpticalNoise]);

  const startVirtualRx = () => {
    rxDecoderRef.current = null;
    rxStartTimeRef.current = performance.now();
    setRxStatus(null);
    setRxDroppedCount(0);
    setRxElapsedSec(0);
    setSimRxEnabled(true);
    setPlaying(true);
  };

  const throughputKbps = (capacity.netCapacityBytes * 8 * fps) / 1000;
  const cimbarSpeedKbps = 850;
  const speedVsCimbar = throughputKbps / cimbarSpeedKbps;
  const isSystematicNow = packetIdx < encoder.totalChunks;

  const handleFileDrop = async (file: File) => {
    const bytes = new Uint8Array(await file.arrayBuffer());
    setPayload({
      bytes,
      filename: file.name,
      mimeType: file.type || 'application/octet-stream',
    });
  };

  const downloadRestored = () => {
    if (!rxStatus?.data) return;
    const blob = new Blob([rxStatus.data as BlobPart], { type: payload.mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `restored-${payload.filename}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="banner info">
        <div>
          <strong>자동 파운틴 스트림 (GF(256) Rateless RLNC)이란?</strong> — 분수대에서 물방울을
          받을 때 <em>어느 방울이 몇 번째로 떨어지든 상관없이</em> 컵이 차기만 하면 되는 원리입니다.
          대용량 파일을 무한한 혼합 Q64 프레임으로 송출하므로, 카메라가 중간에 들어오거나 프레임을
          40~60% 놓쳐도 <strong>총 {encoder.totalChunks}개만 모이면 100% 원본 복원</strong>됩니다.
        </div>
      </div>

      <div className="grid-2">
        {/* Left: Optical Stream Transmitter (TX) */}
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-title">
                <Radio size={16} color="var(--cyan)" />
                광학 송신기 (TX) — {payload.filename}
              </div>
              <div className="panel-sub">
                {formatBytes(payload.bytes.length)} → {encoder.totalChunks}청크 ×{' '}
                {formatBytes(encoder.chunkSize)}/프레임
              </div>
            </div>
            <div className="btn-row">
              <button
                type="button"
                className={`btn btn-sm ${playing ? 'btn-amber' : 'btn-primary'}`}
                onClick={() => setPlaying((p) => !p)}
              >
                {playing ? <Pause size={13} /> : <Play size={13} />}
                {playing ? '일시정지' : '송출 시작'}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setPacketIdx(0)}
                title="패킷 0부터 다시 시작"
              >
                <RotateCcw size={13} />
              </button>
            </div>
          </div>

          <div className="stage-box" style={{ minHeight: 340 }}>
            <canvas ref={txCanvasRef} className="q64-canvas" />
          </div>

          <div className="metric-grid">
            <div className="metric-tile">
              <span className="metric-k">현재 패킷</span>
              <span className="metric-v cyan">
                #{packetIdx}{' '}
                <small style={{ fontSize: 10, color: isSystematicNow ? 'var(--emerald)' : 'var(--amber)' }}>
                  {isSystematicNow ? '원본' : 'RLNC'}
                </small>
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-k">광학 전송 속도</span>
              <span className="metric-v emerald">
                {throughputKbps >= 1000
                  ? `${(throughputKbps / 1000).toFixed(2)} Mbps`
                  : `${throughputKbps.toFixed(0)} kbps`}
              </span>
            </div>
            <div className="metric-tile">
              <span className="metric-k">vs Cimbar (~850 kbps)</span>
              <span className="metric-v">{speedVsCimbar.toFixed(2)}×</span>
            </div>
            <div className="metric-tile">
              <span className="metric-k">최소 필요 프레임</span>
              <span className="metric-v">{encoder.totalChunks}장</span>
            </div>
          </div>

          {/* Demo sizes + Custom File Upload */}
          <div className="preset-row">
            {[32, 64, 128].map((kb) => (
              <button
                key={kb}
                type="button"
                className="preset-chip"
                onClick={() => setPayload(createDemoFountainPayload(kb))}
              >
                <span>테스트 파일 {kb} KB</span>
                <span className="chip-tag">BIN</span>
              </button>
            ))}
            <button
              type="button"
              className="preset-chip"
              onClick={() => fileInputRef.current?.click()}
            >
              <FileUp size={12} /> 내 파일 올리기
            </button>
            <input
              ref={fileInputRef}
              type="file"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFileDrop(f);
              }}
            />
          </div>

          <div className="control-grid">
            <div>
              <div className="field-label">
                <span>스트림 티어 / 격자</span>
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6 }}>
                <select
                  className="select-input"
                  value={tier}
                  onChange={(e) => setTier(e.target.value as ColorTier)}
                >
                  <option value="Q16">Q16 (4b)</option>
                  <option value="Q32">Q32 (5b)</option>
                  <option value="Q64">Q64 (6b)</option>
                </select>
                <select
                  className="select-input"
                  value={gridSize}
                  onChange={(e) => setGridSize(Number(e.target.value) as GridSize)}
                >
                  {[64, 80, 96, 112, 128].map((s) => (
                    <option key={s} value={s}>
                      {s}×{s}
                    </option>
                  ))}
                </select>
                <select
                  className="select-input"
                  value={ecc}
                  onChange={(e) => setEcc(e.target.value as EccLevel)}
                >
                  <option value="L">RS-L</option>
                  <option value="M">RS-M</option>
                  <option value="Q">RS-Q</option>
                </select>
              </div>
            </div>
            <div className="slider-row">
              <div className="field-label">
                <span>송출 프레임 속도 (FPS)</span>
                <span className="mono-val">{fps} FPS</span>
              </div>
              <input
                type="range"
                min={2}
                max={15}
                step={1}
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
              />
            </div>
          </div>
        </div>

        {/* Right: Built-in Real-Time Air-Gap RX Simulator & GF(256) Matrix Rank Visualizer */}
        <div className="panel">
          <div className="panel-head">
            <div>
              <div className="panel-title">
                <Zap size={16} color="var(--emerald)" />
                가상 에어갭 수신 테스트 (실제 비전 디코더 + GF(256) 가우스 소거)
              </div>
              <div className="panel-sub">
                프레임을 강제로 버리고 중간 합류해도 100% 원본 복원되는 과정을 실시간 검증합니다
              </div>
            </div>
            <button
              type="button"
              className={`btn btn-sm ${simRxEnabled && !rxStatus?.complete ? 'btn-crimson' : 'btn-emerald'}`}
              onClick={() => {
                if (simRxEnabled && !rxStatus?.complete) setSimRxEnabled(false);
                else startVirtualRx();
              }}
            >
              {simRxEnabled && !rxStatus?.complete ? '수신 중지' : '에어갭 수신 시작'}
            </button>
          </div>

          <div className="control-grid">
            <div className="slider-row">
              <div className="field-label">
                <span>강제 프레임 드랍률 (패킷 손실)</span>
                <span className="mono-val">{dropRatePct}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={70}
                step={5}
                value={dropRatePct}
                onChange={(e) => setDropRatePct(Number(e.target.value))}
              />
            </div>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingTop: 12 }}>
              <span className="field-label" style={{ margin: 0 }}>
                스마트폰 광학 노이즈(기울기·반사광) 추가
              </span>
              <button
                type="button"
                className={`btn btn-sm ${simOpticalNoise ? 'btn-amber' : ''}`}
                onClick={() => setSimOpticalNoise((v) => !v)}
              >
                {simOpticalNoise ? 'ON' : 'OFF'}
              </button>
            </div>
          </div>

          <div className="cap-card">
            <div className="cap-top">
              <span className="metric-k">GF(256) 가우스 소거 행렬 Rank 진행률</span>
              <span className="cap-big" style={{ fontSize: 16 }}>
                {rxStatus ? `${rxStatus.rank} / ${rxStatus.totalChunks}` : `0 / ${encoder.totalChunks}`}
                <span style={{ fontSize: 12, color: 'var(--cyan)', marginLeft: 8 }}>
                  ({rxStatus ? (rxStatus.progress * 100).toFixed(1) : '0.0'}%)
                </span>
              </span>
            </div>
            <div className="cap-track">
              <div
                className="cap-fill"
                style={{ width: `${rxStatus ? rxStatus.progress * 100 : 0}%` }}
              />
            </div>
            <div className="mono-dim">{rxLastPacketMeta}</div>
          </div>

          {/* Visual Rank Matrix Blocks */}
          <div>
            <div className="field-label">
              <span>실시간 피벗 블록 매트릭스 (총 {encoder.totalChunks}차원)</span>
              <span className="mono-dim">
                드랍된 프레임: {rxDroppedCount}장 · 수신 성공: {rxStatus?.usefulPackets ?? 0}장
              </span>
            </div>
            <div className="rank-grid">
              {Array.from({ length: Math.min(encoder.totalChunks, 160) }, (_, i) => {
                const filled = (rxStatus?.rank ?? 0) > i;
                const isRlnc = filled && i >= Math.floor(encoder.totalChunks * (1 - dropRatePct / 100));
                return (
                  <div
                    key={i}
                    className={`rank-cell ${filled ? (isRlnc ? 'rlnc' : 'filled') : ''}`}
                    title={`Rank #${i + 1}`}
                  />
                );
              })}
            </div>
          </div>

          {rxStatus?.complete && rxStatus.data && (
            <div className="banner ok">
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <CheckCircle2 size={18} />
                <div>
                  <strong>
                    완벽 복원 성공! ({formatBytes(rxStatus.data.length)} · CRC-16{' '}
                    {rxStatus.crcValid ? 'VERIFIED' : 'ERR'})
                  </strong>
                  <div style={{ fontSize: 11, opacity: 0.85 }}>
                    {rxDroppedCount}개 프레임이 드랍되었으나 총 {rxStatus.receivedPackets}개 수신(
                    {rxElapsedSec.toFixed(1)}초)만으로 100% 복원
                  </div>
                </div>
              </div>
              <button type="button" className="btn btn-emerald btn-sm" onClick={downloadRestored}>
                <Download size={13} /> 복원 파일 저장
              </button>
            </div>
          )}

          <div className="panel-sub">
            실제 스마트폰/노트북 간 테스트를 하려면: 이 화면에서 TX를 재생해 두고, 다른 기기에서{' '}
            <strong>DECODE 탭 → 실시간 카메라 스캔</strong>으로 화면을 비추면 그대로 수신됩니다!
          </div>
        </div>
      </div>
    </div>
  );
};
