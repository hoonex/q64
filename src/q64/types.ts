export type ColorTier = 'Q8' | 'Q16' | 'Q32' | 'Q64';
export type EccLevel = 'L' | 'M' | 'Q' | 'H';
export type CompressionMode = 'auto' | 'none' | 'deflate' | 'dict-deflate';
export type PayloadMode = 'static-text' | 'static-file' | 'fountain-packet';

export const VALID_GRID_SIZES = [
  48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 256,
] as const;

export type GridSize = (typeof VALID_GRID_SIZES)[number];

export interface RGB {
  r: number;
  g: number;
  b: number;
}

export interface Oklab {
  L: number;
  a: number;
  b: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface Q64Header {
  version: number;
  tier: ColorTier;
  ecc: EccLevel;
  gridSize: GridSize;
  compression: Exclude<CompressionMode, 'auto'>;
  mode: PayloadMode;
  /** Compressed frame byte length (static) or total original file bytes (fountain) */
  payloadLen: number;
  /** CRC-32 of original uncompressed payload (static), or (streamId<<16 | packetIndex) for fountain */
  metaA: number;
  /** Extra 16-bit metadata (static: flags; fountain: fileCrc16) */
  metaB: number;
}

export interface EncodeOptions {
  tier?: ColorTier;
  ecc?: EccLevel;
  gridSize?: GridSize | 'auto';
  compression?: CompressionMode;
  filename?: string;
  mimeType?: string;
}

export type EccScheme = 'Soft-RS' | 'IRA-LDPC' | 'MLC-LDPC';

export interface CapacityBreakdown {
  gridSize: GridSize;
  tier: ColorTier;
  ecc: EccLevel;
  eccScheme: EccScheme;
  bitsPerCell: number;
  totalCells: number;
  dataCells: number;
  pilotCells: number;
  overheadPercent: number;
  rawCapacityBytes: number;
  netCapacityBytes: number;
  rsBlocks: number;
  rsParityPerBlock: number;
  vsQrV40Multiplier: number;
}

export interface Q64EncodedFrame {
  gridSize: GridSize;
  header: Q64Header;
  /** Flat array of length gridSize * gridSize holding sRGB 0xRRGGBB per cell */
  cellColors: Uint32Array;
  /** Cell role map for inspection/visualization */
  cellRoles: Uint8Array;
  capacity: CapacityBreakdown;
  rawInputBytes: number;
  compressedBytes: number;
  compressionRatio: number;
  usedCompression: Exclude<CompressionMode, 'auto'>;
  /** Fountain metadata if mode === 'fountain-packet' */
  fountain?: {
    streamId: number;
    packetIndex: number;
    totalChunks: number;
    chunkSize: number;
    totalFileBytes: number;
    systematic: boolean;
  };
}

export interface PilotCalibrationSample {
  gridRow: number;
  gridCol: number;
  observedRgb: RGB[]; // 6 anchors: Black, White, MidGray, Red, Green, Blue
  calibratedRgb: RGB[];
  contrast: number;
  healthy: boolean;
  shiftX: number;
  shiftY: number;
}

export interface ConstellationSample {
  rawLab: Oklab;
  calibratedLab: Oklab;
  symbol: number;
  confidence: number;
}

export interface DecodeTelemetry {
  decodeMs: number;
  detectedCorners: [Point2D, Point2D, Point2D, Point2D];
  rotationDeg: 0 | 90 | 180 | 270;
  headerSource: 'primary' | 'mirror';
  headerErrorsCorrected: number;
  pilotsTotal: number;
  pilotsHealthy: number;
  pilotSamples: PilotCalibrationSample[];
  constellationSamples: ConstellationSample[];
  /** Per-cell confidence (0..1) on the gridSize x gridSize grid for HUD heatmap */
  confidenceMap: Float32Array;
  avgConfidence: number;
  eccScheme: EccScheme;
  rsBlocksTotal: number;
  rsBlocksRecovered: number;
  rsErrorsCorrected: number;
  rsErasuresCorrected: number;
  ldpcIterations: number;
  msbPlaneLocked?: boolean;
  softErasureTriggered: boolean;
  adaptiveEqualizerUsed: boolean;
  deconvolutionUsed: boolean;
  temporalFramesFused: number;
  crcValid: boolean;
}

export interface DecodedStaticPayload {
  kind: 'text' | 'file';
  text?: string;
  bytes: Uint8Array;
  filename?: string;
  mimeType?: string;
}

export interface DecodedFountainPacket {
  kind: 'fountain-packet';
  streamId: number;
  packetIndex: number;
  totalChunks: number;
  chunkSize: number;
  totalFileBytes: number;
  fileCrc16: number;
  data: Uint8Array;
}

export interface DecodeResult {
  ok: boolean;
  error?: string;
  header?: Q64Header;
  payload?: DecodedStaticPayload | DecodedFountainPacket;
  telemetry?: DecodeTelemetry;
}

export interface ChannelStressParams {
  /** Gaussian lens blur sigma in pixels (0..4) */
  blurSigma: number;
  /** 3D perspective tilt strength (-0.25..0.25) */
  perspectiveTilt: number;
  /** In-plane rotation degrees (-45..45) */
  rotationDeg: number;
  /** Lighting color temperature shift (-1 warm 2800K .. +1 cool 9000K) */
  colorTempShift: number;
  /** RGB channel crosstalk matrix bleed (0..0.35) */
  rgbCrosstalk: number;
  /** Specular spotlight glare intensity (0..0.75) */
  spotlightGlare: number;
  /** Uneven directional shadow gradient (0..0.6) */
  shadowGradient: number;
  /** Sensor ISO noise sigma in 0..255 scale (0..28) */
  sensorNoise: number;
  /** Gamma mismatch exponent (0.65..1.6, 1.0 = neutral) */
  gammaShift: number;
  /** Random circular smudge/occlusion count (0..6) */
  smudgeCount: number;
  /** Smudge radius as fraction of image width (0.02..0.1) */
  smudgeRadius: number;
}

export const DEFAULT_STRESS_PARAMS: ChannelStressParams = {
  blurSigma: 0,
  perspectiveTilt: 0,
  rotationDeg: 0,
  colorTempShift: 0,
  rgbCrosstalk: 0,
  spotlightGlare: 0,
  shadowGradient: 0,
  sensorNoise: 0,
  gammaShift: 1.0,
  smudgeCount: 0,
  smudgeRadius: 0.045,
};
