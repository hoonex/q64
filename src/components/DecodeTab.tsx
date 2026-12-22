import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Aperture,
  Camera,
  CameraOff,
  Check,
  Copy,
  Download,
  ImageUp,
  Play,
  Radio,
  ScanLine,
  X,
} from 'lucide-react';
import {
  decodeQ64ImageData,
  FountainDecoder,
  StaticOpticalFusion,
  type DecodeResult,
  type FountainDecodeStatus,
  type RawImage,
} from '../q64';
import { TelemetryHud } from './TelemetryHud';

interface DecodeTabProps {
  incomingImage: RawImage | null;
  onConsumeIncoming: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const DecodeTab: React.FC<DecodeTabProps> = ({ incomingImage, onConsumeIncoming }) => {
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [decodeResult, setDecodeResult] = useState<DecodeResult | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [sandboxHtml, setSandboxHtml] = useState<string | null>(null);

  // Live Fountain Stream Receiver state & Multi-Frame Static Optical Fusion engine
  const fountainDecoderRef = useRef<FountainDecoder | null>(null);
  const [fountainStatus, setFountainStatus] = useState<FountainDecodeStatus | null>(null);
  const staticFusionRef = useRef<StaticOpticalFusion>(new StaticOpticalFusion());
  const [fusionProgress, setFusionProgress] = useState<{
    active: boolean;
    frames: number;
    lockedBlocks: number;
    totalBlocks: number;
    snrGainDb: number;
    msbLocked: boolean;
  } | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const shutterInputRef = useRef<HTMLInputElement | null>(null);
  const [capturingHighRes, setCapturingHighRes] = useState(false);

  const drawCornersOnCanvas = (
    canvas: HTMLCanvasElement,
    corners: { x: number; y: number }[],
    ok: boolean
  ) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.strokeStyle = ok ? '#10b981' : '#f59e0b';
    ctx.lineWidth = Math.max(3, canvas.width / 180);
    ctx.beginPath();
    ctx.moveTo(corners[0].x, corners[0].y);
    for (let i = 1; i < 4; i++) ctx.lineTo(corners[i].x, corners[i].y);
    ctx.closePath();
    ctx.stroke();

    for (let i = 0; i < 4; i++) {
      ctx.beginPath();
      ctx.arc(corners[i].x, corners[i].y, Math.max(5, canvas.width / 90), 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#38bdf8' : ok ? '#10b981' : '#f59e0b';
      ctx.fill();
    }
  };

  const processRawImage = useCallback((raw: RawImage, drawToPreview = true, useFusion = false) => {
    const res = useFusion
      ? staticFusionRef.current.processFrame(raw)
      : decodeQ64ImageData(raw);
    setDecodeResult(res);
    if (useFusion) {
      const fp = staticFusionRef.current.getProgress();
      setFusionProgress(fp.active ? fp : null);
    } else {
      setFusionProgress(null);
    }

    if (res.ok && res.payload?.kind === 'fountain-packet') {
      const pkt = res.payload;
      if (
        !fountainDecoderRef.current ||
        fountainDecoderRef.current.streamId !== pkt.streamId ||
        fountainDecoderRef.current.totalChunks !== pkt.totalChunks
      ) {
        fountainDecoderRef.current = new FountainDecoder({
          streamId: pkt.streamId,
          totalChunks: pkt.totalChunks,
          chunkSize: pkt.chunkSize,
          totalFileBytes: pkt.totalFileBytes,
          fileCrc16: pkt.fileCrc16,
        });
      }
      const st = fountainDecoderRef.current.addPacket(pkt);
      setFountainStatus(st);
    } else if (res.ok && res.payload?.kind === 'file') {
      if (res.payload.mimeType?.startsWith('image/')) {
        const blob = new Blob([res.payload.bytes as BlobPart], { type: res.payload.mimeType });
        setPreviewUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return URL.createObjectURL(blob);
        });
      } else {
        setPreviewUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return null;
        });
      }
    }

    if (drawToPreview && previewCanvasRef.current) {
      const canvas = previewCanvasRef.current;
      canvas.width = raw.width;
      canvas.height = raw.height;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.putImageData(new ImageData(new Uint8ClampedArray(raw.data), raw.width, raw.height), 0, 0);
        if (res.telemetry?.detectedCorners) {
          drawCornersOnCanvas(canvas, res.telemetry.detectedCorners, res.ok);
        }
      }
    }
    return res;
  }, []);

  // Handle incoming image sent from Encode tab
  useEffect(() => {
    if (incomingImage) {
      processRawImage(incomingImage, true);
      onConsumeIncoming();
    }
  }, [incomingImage, onConsumeIncoming, processRawImage]);

  const stopCamera = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    setCameraActive(false);
  }, []);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const startCamera = async () => {
    setCameraError(null);
    fountainDecoderRef.current = null;
    setFountainStatus(null);
    staticFusionRef.current.reset();
    setFusionProgress(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
        },
        audio: false,
      });
      // Request continuous autofocus where supported (Android Chrome)
      const track = stream.getVideoTracks()[0];
      if (track && 'applyConstraints' in track) {
        try {
          await track.applyConstraints({
            advanced: [{ focusMode: 'continuous' } as MediaTrackConstraintSet],
          });
        } catch {
          // Ignore unsupported browser constraint
        }
      }
      streamRef.current = stream;
      setCameraActive(true);
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      });
    } catch (e) {
      setCameraError(
        `카메라 권한을 열 수 없습니다: ${e instanceof Error ? e.message : String(e)}`
      );
    }
  };

  // Real-time 1080p native camera scan loop with Two-Stage Vision + Multi-Frame Static Optical Fusion!
  useEffect(() => {
    if (!cameraActive) return;
    let lastScan = 0;
    let active = true;

    const tick = (now: number) => {
      if (!active) return;
      const video = videoRef.current;
      const cap = captureCanvasRef.current;
      const ov = overlayRef.current;

      if (video && cap && ov && video.readyState >= 2 && now - lastScan >= 130) {
        lastScan = now;
        // Preserve full native sharpness up to 1600px (vision.ts downscales ONLY finder detection!)
        const maxDim = 1600;
        const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
        const w = Math.max(160, Math.round(video.videoWidth * scale));
        const h = Math.max(120, Math.round(video.videoHeight * scale));
        cap.width = w;
        cap.height = h;
        ov.width = w;
        ov.height = h;

        const cctx = cap.getContext('2d', { willReadFrequently: true });
        const octx = ov.getContext('2d');
        if (cctx && octx) {
          cctx.drawImage(video, 0, 0, w, h);
          const imgData = cctx.getImageData(0, 0, w, h);
          const res = processRawImage({ data: imgData.data, width: w, height: h }, false, true);
          octx.clearRect(0, 0, w, h);
          if (res.telemetry?.detectedCorners) {
            drawCornersOnCanvas(ov, res.telemetry.detectedCorners, res.ok);
          }
          // If static code decoded cleanly, stop scanning automatically!
          if (res.ok && res.payload?.kind !== 'fountain-packet') {
            stopCamera();
            if (previewCanvasRef.current) {
              const pCanvas = previewCanvasRef.current;
              pCanvas.width = w;
              pCanvas.height = h;
              const pctx = pCanvas.getContext('2d');
              if (pctx) {
                pctx.putImageData(imgData, 0, 0);
                if (res.telemetry?.detectedCorners) {
                  drawCornersOnCanvas(pCanvas, res.telemetry.detectedCorners, true);
                }
              }
            }
            return;
          }
        }
      }
      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      active = false;
      cancelAnimationFrame(rafRef.current);
    };
  }, [cameraActive, processRawImage, stopCamera]);

  const decodeBlobOrFile = useCallback(
    (file: Blob) => {
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        // Keep up to 3200px native resolution so 12MP smartphone photos preserve ~11 px/cell on 256x256 (36-42 KB) codes!
        const maxDim = 3200;
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const w = Math.round(img.width * scale);
        const h = Math.round(img.height * scale);
        const canvas = document.createElement('canvas');
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(img, 0, 0, w, h);
          const imgData = ctx.getImageData(0, 0, w, h);
          processRawImage({ data: imgData.data, width: w, height: h }, true, false);
        }
        URL.revokeObjectURL(url);
        setCapturingHighRes(false);
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        setCapturingHighRes(false);
      };
      img.src = url;
    },
    [processRawImage]
  );

  const decodeUploadedImage = decodeBlobOrFile;

  /**
   * 12MP High-Resolution Still Photo Capture for 22-42 KB ultra-dense (208x208..256x256) Q64 codes!
   * Uses ImageCapture.takePhoto() directly on Android Chrome live stream, or opens native camera shutter.
   */
  const captureHighResPhoto = async () => {
    const track = streamRef.current?.getVideoTracks()[0];
    const ImageCaptureCtor = (
      window as unknown as {
        ImageCapture?: new (t: MediaStreamTrack) => { takePhoto: () => Promise<Blob> };
      }
    ).ImageCapture;

    if (track && ImageCaptureCtor) {
      setCapturingHighRes(true);
      try {
        const ic = new ImageCaptureCtor(track);
        const blob = await ic.takePhoto();
        stopCamera();
        decodeBlobOrFile(blob);
        return;
      } catch {
        setCapturingHighRes(false);
      }
    }
    // Fallback: native OS rear camera 12MP shutter (works on iOS Safari & Android Chrome!)
    shutterInputRef.current?.click();
  };

  // Support Ctrl+V image paste anywhere on Decode tab
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const item = Array.from(e.clipboardData?.items ?? []).find((i) =>
        i.type.startsWith('image/')
      );
      if (item) {
        const f = item.getAsFile();
        if (f) decodeUploadedImage(f);
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [decodeUploadedImage]);

  const downloadDecodedBytes = (bytes: Uint8Array, filename: string, mimeType: string) => {
    const blob = new Blob([bytes as BlobPart], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const isHtmlApp =
    decodeResult?.ok &&
    decodeResult.payload?.kind === 'file' &&
    (decodeResult.payload.mimeType?.includes('html') ||
      decodeResult.payload.filename?.endsWith('.html'));

  return (
    <div className="grid-2">
      {/* Left: Camera & Image Input */}
      <div className="panel">
        <div className="panel-head">
          <div>
            <div className="panel-title">
              <ScanLine size={16} color="var(--cyan)" />
              Q64 광학 비전 디코더 (카메라 · 이미지)
            </div>
            <div className="panel-sub">
              정적 1장 스캔 및 실시간 파운틴 스트림 자동 수신 지원 · Ctrl+V 붙여넣기 가능
            </div>
          </div>
          <div className="btn-row">
            {!cameraActive ? (
              <button type="button" className="btn btn-primary btn-sm" onClick={startCamera}>
                <Camera size={13} /> 실시간 스캔
              </button>
            ) : (
              <button type="button" className="btn btn-crimson btn-sm" onClick={stopCamera}>
                <CameraOff size={13} /> 정지
              </button>
            )}
            <button
              type="button"
              className="btn btn-emerald btn-sm"
              disabled={capturingHighRes}
              onClick={() => void captureHighResPhoto()}
              title="12MP 고화질 사진 셔터로 22~42 KB 초고밀도(224×224 / 256×256) 코드를 선명하게 스캔합니다"
            >
              <Aperture size={13} /> {capturingHighRes ? '촬영 중...' : '12MP 초고화질 스냅'}
            </button>
            <input
              ref={shutterInputRef}
              type="file"
              accept="image/*"
              capture="environment"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) {
                  stopCamera();
                  setCapturingHighRes(true);
                  decodeBlobOrFile(f);
                }
                e.target.value = '';
              }}
            />
          </div>
        </div>

        {cameraError && <div className="banner err">{cameraError}</div>}

        {cameraActive ? (
          <div className="video-stage">
            <video ref={videoRef} playsInline muted />
            <canvas ref={overlayRef} className="overlay" />
            <canvas ref={captureCanvasRef} style={{ display: 'none' }} />
          </div>
        ) : (
          <>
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
                if (f) decodeUploadedImage(f);
              }}
            >
              <ImageUp size={24} color="var(--cyan)" />
              <div className="dropzone-title">
                Q64 이미지(PNG/JPG)를 드래그하거나 클릭 · Ctrl+V 붙여넣기
              </div>
              <div className="dropzone-sub">
                90°/180°/270° 회전·원근 기울기·조명 변색·반사광 자동 보정
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) decodeUploadedImage(f);
                }}
              />
            </div>

            <div className="stage-box" style={{ minHeight: 280 }}>
              <canvas
                ref={previewCanvasRef}
                className="q64-canvas smooth"
                style={{ display: decodeResult ? 'block' : 'none' }}
              />
              {!decodeResult && (
                <div className="panel-sub">
                  인코더 탭에서 "디코더 즉시 검증"을 누르거나 이미지를 올려보세요.
                </div>
              )}
            </div>
          </>
        )}

        {/* Multi-Frame Static Optical Fusion HUD during live camera scan */}
        {cameraActive && fusionProgress && fusionProgress.active && !decodeResult?.ok && (
          <div className="cap-card">
            <div className="cap-top">
              <span className="panel-title" style={{ fontSize: 12.5 }}>
                멀티프레임 LLR 광학 누적 ({fusionProgress.frames}프레임 · +{fusionProgress.snrGainDb.toFixed(1)} dB)
              </span>
              <span className="mono-val">
                {fusionProgress.msbLocked ? 'MSB✓ · ' : ''}
                {fusionProgress.lockedBlocks} / {fusionProgress.totalBlocks} 블록 잠금
              </span>
            </div>
            <div className="cap-track">
              <div
                className="cap-fill"
                style={{
                  width: `${Math.max(
                    6,
                    (fusionProgress.lockedBlocks / Math.max(1, fusionProgress.totalBlocks)) * 100
                  )}%`,
                }}
              />
            </div>
            <div className="mono-dim">
              손을 잠깐만 고정하세요 — 복구된 RS 블록을 프레임마다 누적 잠금하고 모니터 모아레를 상쇄 중입니다.
            </div>
          </div>
        )}

        {/* Live Fountain Stream Receiver Progress when scanning multi-frame stream */}
        {fountainStatus && (
          <div className="cap-card">
            <div className="cap-top">
              <span className="panel-title" style={{ fontSize: 13 }}>
                <Radio size={14} color="var(--cyan)" />
                실시간 파운틴 스트림 수신 (Stream #{fountainStatus.streamId.toString(16)})
              </span>
              <span className="mono-val">
                Rank {fountainStatus.rank} / {fountainStatus.totalChunks} (
                {(fountainStatus.progress * 100).toFixed(1)}%)
              </span>
            </div>
            <div className="cap-track">
              <div
                className="cap-fill"
                style={{ width: `${Math.min(100, fountainStatus.progress * 100)}%` }}
              />
            </div>
            {fountainStatus.complete && fountainStatus.data && (
              <div className="banner ok">
                <span>
                  복원 완료! {formatBytes(fountainStatus.data.length)} (CRC-16{' '}
                  {fountainStatus.crcValid ? 'VERIFIED' : 'MISMATCH'})
                </span>
                <button
                  type="button"
                  className="btn btn-emerald btn-sm"
                  onClick={() =>
                    downloadDecodedBytes(
                      fountainStatus.data!,
                      `q64-stream-${fountainStatus.streamId.toString(16)}.bin`,
                      'application/octet-stream'
                    )
                  }
                >
                  <Download size={13} /> 파일 저장
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Right: Decoded Output & Optical Telemetry HUD */}
      <div className="panel">
        <div className="panel-head">
          <div className="panel-title">복원 결과 & 광학 텔레메트리 HUD</div>
          {decodeResult?.header && (
            <span className="version-pill">
              {decodeResult.header.tier} · {decodeResult.header.gridSize}×{decodeResult.header.gridSize} · RS-
              {decodeResult.header.ecc}
            </span>
          )}
        </div>

        {!decodeResult && (
          <div className="panel-sub" style={{ padding: '32px 0', textAlign: 'center' }}>
            스캔 또는 이미지 업로드 후 Oklab 보정 성상도, Soft-LLR 히트맵, 파일럿 복원 결과가 여기에 표시됩니다.
          </div>
        )}

        {decodeResult && !decodeResult.ok && (
          <div className="banner err">
            <span>{decodeResult.error}</span>
          </div>
        )}

        {decodeResult?.ok && decodeResult.payload && (
          <>
            <div className="banner ok">
              <span>
                <strong>복원 성공!</strong>{' '}
                {decodeResult.payload.kind === 'text'
                  ? `UTF-8 텍스트 ${formatBytes(decodeResult.payload.bytes.length)}`
                  : decodeResult.payload.kind === 'file'
                    ? `파일 "${decodeResult.payload.filename}" (${formatBytes(decodeResult.payload.bytes.length)})`
                    : decodeResult.payload.kind === 'fountain-packet'
                      ? `파운틴 패킷 #${decodeResult.payload.packetIndex}`
                      : ''}
              </span>
              <div className="btn-row">
                {decodeResult.payload.kind === 'text' && (
                  <button
                    type="button"
                    className="btn btn-emerald btn-sm"
                    onClick={() => {
                      if (decodeResult.payload?.kind === 'text' && decodeResult.payload.text) {
                        void navigator.clipboard.writeText(decodeResult.payload.text);
                        setCopied(true);
                        setTimeout(() => setCopied(false), 1600);
                      }
                    }}
                  >
                    {copied ? <Check size={13} /> : <Copy size={13} />}
                    {copied ? '복사됨' : '복사'}
                  </button>
                )}
                {isHtmlApp && decodeResult.payload.kind === 'file' && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => {
                      if (decodeResult.payload?.kind === 'file') {
                        setSandboxHtml(new TextDecoder().decode(decodeResult.payload.bytes));
                      }
                    }}
                  >
                    <Play size={13} /> 내장 HTML5 앱 실행!
                  </button>
                )}
                {decodeResult.payload.kind === 'file' && (
                  <button
                    type="button"
                    className="btn btn-emerald btn-sm"
                    onClick={() => {
                      if (decodeResult.payload?.kind === 'file') {
                        downloadDecodedBytes(
                          decodeResult.payload.bytes,
                          decodeResult.payload.filename ?? 'decoded.bin',
                          decodeResult.payload.mimeType ?? 'application/octet-stream'
                        );
                      }
                    }}
                  >
                    <Download size={13} /> 다운로드
                  </button>
                )}
              </div>
            </div>

            {decodeResult.payload.kind === 'text' && (
              <textarea
                className="code-input"
                readOnly
                value={decodeResult.payload.text}
                style={{ minHeight: 130 }}
              />
            )}

            {decodeResult.payload.kind === 'file' && previewUrl && (
              <div className="stage-box" style={{ minHeight: 180 }}>
                <img
                  src={previewUrl}
                  alt={decodeResult.payload.filename}
                  style={{ maxWidth: '100%', maxHeight: 240, borderRadius: 6 }}
                />
              </div>
            )}
          </>
        )}

        {decodeResult?.telemetry && decodeResult.header && (
          <TelemetryHud
            telemetry={decodeResult.telemetry}
            tier={decodeResult.header.tier}
            gridSize={decodeResult.header.gridSize}
          />
        )}
      </div>

      {/* Sandboxed Offline Embedded HTML5 App Runner Modal */}
      {sandboxHtml && (
        <div className="modal-backdrop" onClick={() => setSandboxHtml(null)}>
          <div className="modal-box" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <span className="panel-title" style={{ fontSize: 13.5 }}>
                <Play size={14} color="var(--emerald)" />
                Q64 단 1장에서 복원된 100% 오프라인 HTML5 앱 (Sandbox)
              </span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setSandboxHtml(null)}
              >
                <X size={14} /> 닫기
              </button>
            </div>
            <iframe
              title="Q64 Embedded Offline App"
              sandbox="allow-scripts"
              srcDoc={sandboxHtml}
              className="modal-iframe"
            />
          </div>
        </div>
      )}
    </div>
  );
};
