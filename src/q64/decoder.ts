/**
 * Q64 End-to-End Optical Decoder with Real-Camera Multi-Pass Equalizer & Temporal Frame Fusion.
 *
 * Pipeline:
 *  1. Two-Stage Vision Lock: fast finder scan -> full-resolution 1080p sub-pixel corner refinement -> Homography
 *  2. Dual Monochrome RS(32,16) Header Lock (0/90/180/270 auto-rotation + grid size)
 *  3. Distributed 2x3 Micro-Pilot Calibration (glare-aware gamma bisection + local 3x4 affine inverse matrix)
 *  4. Multi-Pass Block-Combining Demodulation & Soft-Erasure RS:
 *       - Pass 0: Direct Toe-Stabilized Optical Demodulation
 *       - Pass 1: Self-Adaptive Channel/Constellation Equalizer (1D K-Means for Q64 / 3D Damped EM for Q8-Q32)
 *                 -> Eliminates smartphone HDR S-curve & monitor color-profile tone shifts!
 *       - Pass 2: 2D Zero-Forcing Neighbor ISI Deconvolution (alpha=0.35 & 0.55) + Adaptive Equalizer
 *                 -> Eliminates lens PSF defocus blur & screen subpixel bleed!
 *  5. StaticOpticalFusion (for Live Camera Scanning):
 *       - Permanently locks every RS-verified block across consecutive camera frames
 *       - Coherently averages calibrated linear RGB across frames (+6 to +9 dB SNR, cancels LCD moiré!)
 */

import { buildCalibrationField, calibrateCellColor } from './calibration';
import { decompressPayload, unpackFileEnvelope, utf8Decode } from './compression';
import type { RawImage } from './encoder';
import { crc32 } from './gf256';
import {
  createSymbolMask,
  getCapacityBreakdown,
  getGridLayout,
  planRsBlocks,
  type RsBlockPlan,
} from './layout';
import { CONSTELLATIONS, demodulateOptical, linearToOpticalCoord } from './oklab';
import { rsDecodeSoft } from './rs';
import type {
  ColorTier,
  ConstellationSample,
  DecodedFountainPacket,
  DecodedStaticPayload,
  DecodeResult,
  DecodeTelemetry,
  GridSize,
  Q64Header,
} from './types';
import { createHomographyCellSampler, lockQ64Geometry } from './vision';

function gray2(v: number): number {
  return v ^ (v >> 1);
}

/**
 * Repacks symbol stream + per-symbol confidences into byte stream + per-byte minimum confidences.
 */
function symbolsToBytesWithConfidence(
  symbols: Uint8Array,
  symbolConfidences: Float32Array,
  bitsPerCell: number,
  byteCount: number
): { bytes: Uint8Array; byteConfidences: Float32Array } {
  const bytes = new Uint8Array(byteCount);
  const byteConfidences = new Float32Array(byteCount);
  byteConfidences.fill(1.0);

  let bitPos = 0;
  const totalBits = byteCount * 8;

  for (let s = 0; s < symbols.length && bitPos < totalBits; s++) {
    const sym = symbols[s];
    const conf = symbolConfidences[s];
    for (let b = bitsPerCell - 1; b >= 0 && bitPos < totalBits; b--) {
      const byteIdx = bitPos >> 3;
      const bitOffset = 7 - (bitPos & 7);
      if ((sym >>> b) & 1) {
        bytes[byteIdx] |= 1 << bitOffset;
      }
      if (conf < byteConfidences[byteIdx]) {
        byteConfidences[byteIdx] = conf;
      }
      bitPos++;
    }
  }

  return { bytes, byteConfidences };
}

function deinterleaveToBlocks(
  interleavedBytes: Uint8Array,
  interleavedConf: Float32Array,
  rsPlan: RsBlockPlan
): { blockData: Uint8Array[]; blockConf: Float32Array[] } {
  const blockData: Uint8Array[] = rsPlan.blockLengths.map((len) => new Uint8Array(len));
  const blockConf: Float32Array[] = rsPlan.blockLengths.map((len) => new Float32Array(len));
  const maxBlockLen = Math.max(...rsPlan.blockLengths);
  let readIdx = 0;
  for (let pos = 0; pos < maxBlockLen; pos++) {
    for (let b = 0; b < rsPlan.blockCount; b++) {
      if (pos < rsPlan.blockLengths[b]) {
        blockData[b][pos] = interleavedBytes[readIdx];
        blockConf[b][pos] = interleavedConf[readIdx];
        readIdx++;
      }
    }
  }
  return { blockData, blockConf };
}

/** 1D Quantile-initialized K-Means to learn exact 4 optical channel tone levels for Q64 */
function fit1D4Levels(vals: Float64Array): [number, number, number, number] {
  const n = vals.length;
  const sorted = Float64Array.from(vals).sort();
  const c: [number, number, number, number] = [
    sorted[Math.floor(n * 0.125)],
    sorted[Math.floor(n * 0.375)],
    sorted[Math.floor(n * 0.625)],
    sorted[Math.floor(n * 0.875)],
  ];
  for (let it = 0; it < 10; it++) {
    const sum = [0, 0, 0, 0];
    const cnt = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      let best = 0;
      let bd = Math.abs(v - c[0]);
      for (let k = 1; k < 4; k++) {
        const d = Math.abs(v - c[k]);
        if (d < bd) {
          bd = d;
          best = k;
        }
      }
      sum[best] += v;
      cnt[best]++;
    }
    for (let k = 0; k < 4; k++) {
      if (cnt[k] > 8) c[k] = sum[k] / cnt[k];
    }
    c.sort((a, b) => a - b);
  }
  return c;
}

/**
 * Self-Adaptive Blind Demodulator in Toe-Stabilized Optical Space u(x):
 *  - Q64: Learns exact per-channel 4-level centers in u-space (where [0, 96, 174, 255] are evenly spaced,
 *         so K-Means NEVER merges dark levels while accurately tracking smartphone HDR S-curves & color profiles!)
 *  - Q8/Q16/Q32: Runs damped 3D K-Means adaptation in Toe-Stabilized Optical Space
 */
function demodulateAdaptive(
  linR: Float64Array,
  linG: Float64Array,
  linB: Float64Array,
  tier: ColorTier,
  mask: Uint8Array
): { symbols: Uint8Array; confidences: Float32Array } {
  const M = linR.length;
  const symbols = new Uint8Array(M);
  const confidences = new Float32Array(M);

  if (tier === 'Q64') {
    const uR = new Float64Array(M);
    const uG = new Float64Array(M);
    const uB = new Float64Array(M);
    for (let i = 0; i < M; i++) {
      const u = linearToOpticalCoord(linR[i], linG[i], linB[i]);
      uR[i] = u[0];
      uG[i] = u[1];
      uB[i] = u[2];
    }

    const cR = fit1D4Levels(uR);
    const cG = fit1D4Levels(uG);
    const cB = fit1D4Levels(uB);

    const demod1D = (v: number, c: [number, number, number, number]) => {
      let best = 0;
      let d1 = Infinity;
      let d2 = Infinity;
      for (let k = 0; k < 4; k++) {
        const d = Math.abs(v - c[k]);
        if (d < d1) {
          d2 = d1;
          d1 = d;
          best = k;
        } else if (d < d2) {
          d2 = d;
        }
      }
      return { lv: best, conf: (d2 - d1) / (d2 + 1e-4) };
    };

    for (let i = 0; i < M; i++) {
      const dr = demod1D(uR[i], cR);
      const dg = demod1D(uG[i], cG);
      const db = demod1D(uB[i], cB);
      const sym = (gray2(dr.lv) << 4) | (gray2(dg.lv) << 2) | gray2(db.lv);
      symbols[i] = sym ^ mask[i];
      confidences[i] = Math.min(dr.conf, dg.conf, db.conf);
    }
    return { symbols, confidences };
  }

  // Q8 / Q16 / Q32: Damped 3D K-Means in Toe-Stabilized Optical Space
  const cons = CONSTELLATIONS[tier];
  const K = cons.size;
  const uPts: [number, number, number][] = new Array(M);
  for (let i = 0; i < M; i++) {
    uPts[i] = linearToOpticalCoord(linR[i], linG[i], linB[i]);
  }
  const centers: [number, number, number][] = cons.opticalCoords.map((p) => [p[0], p[1], p[2]]);

  for (let it = 0; it < 4; it++) {
    const sx = new Float64Array(K);
    const sy = new Float64Array(K);
    const sz = new Float64Array(K);
    const cnt = new Int32Array(K);
    for (let i = 0; i < M; i++) {
      const u = uPts[i];
      let best = 0;
      let bd2 = Infinity;
      for (let k = 0; k < K; k++) {
        const c = centers[k];
        const d2 = (u[0] - c[0]) ** 2 + (u[1] - c[1]) ** 2 + (u[2] - c[2]) ** 2;
        if (d2 < bd2) {
          bd2 = d2;
          best = k;
        }
      }
      sx[best] += u[0];
      sy[best] += u[1];
      sz[best] += u[2];
      cnt[best]++;
    }
    // Damped update (70% empirical mean + 30% ideal anchor so noisy clusters never collapse)
    for (let k = 0; k < K; k++) {
      if (cnt[k] >= 6) {
        const ideal = cons.opticalCoords[k];
        centers[k] = [
          (sx[k] / cnt[k]) * 0.72 + ideal[0] * 0.28,
          (sy[k] / cnt[k]) * 0.72 + ideal[1] * 0.28,
          (sz[k] / cnt[k]) * 0.72 + ideal[2] * 0.28,
        ];
      }
    }
  }

  for (let i = 0; i < M; i++) {
    const u = uPts[i];
    let best = 0;
    let d1sq = Infinity;
    let d2sq = Infinity;
    for (let k = 0; k < K; k++) {
      const c = centers[k];
      const d2 = (u[0] - c[0]) ** 2 + (u[1] - c[1]) ** 2 + (u[2] - c[2]) ** 2;
      if (d2 < d1sq) {
        d2sq = d1sq;
        d1sq = d2;
        best = k;
      } else if (d2 < d2sq) {
        d2sq = d2;
      }
    }
    const d1 = Math.sqrt(d1sq);
    const d2 = Math.sqrt(d2sq);
    symbols[i] = best ^ mask[i];
    confidences[i] = Math.max(0, Math.min(1, (d2 - d1) / (d2 + 1e-4)));
  }
  return { symbols, confidences };
}

/** 2D Zero-Forcing Neighbor ISI Deconvolution over calibrated NxN linear grid */
function apply2DDeconvolution(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  N: GridSize,
  indices: Int32Array,
  alpha: number
): { linR: Float64Array; linG: Float64Array; linB: Float64Array } {
  const M = indices.length;
  const linR = new Float64Array(M);
  const linG = new Float64Array(M);
  const linB = new Float64Array(M);

  for (let i = 0; i < M; i++) {
    const phys = indices[i];
    const r = Math.floor(phys / N);
    const c = phys % N;
    let sr = 0;
    let sg = 0;
    let sb = 0;
    let cnt = 0;
    if (r > 0) {
      const k = (r - 1) * N + c;
      sr += gridR[k];
      sg += gridG[k];
      sb += gridB[k];
      cnt++;
    }
    if (r < N - 1) {
      const k = (r + 1) * N + c;
      sr += gridR[k];
      sg += gridG[k];
      sb += gridB[k];
      cnt++;
    }
    if (c > 0) {
      const k = r * N + (c - 1);
      sr += gridR[k];
      sg += gridG[k];
      sb += gridB[k];
      cnt++;
    }
    if (c < N - 1) {
      const k = r * N + (c + 1);
      sr += gridR[k];
      sg += gridG[k];
      sb += gridB[k];
      cnt++;
    }
    const inv = cnt > 0 ? 1 / cnt : 1;
    linR[i] = Math.max(0, Math.min(1.15, gridR[phys] + alpha * (gridR[phys] - sr * inv)));
    linG[i] = Math.max(0, Math.min(1.15, gridG[phys] + alpha * (gridG[phys] - sg * inv)));
    linB[i] = Math.max(0, Math.min(1.15, gridB[phys] + alpha * (gridB[phys] - sb * inv)));
  }

  return { linR, linG, linB };
}

interface RsPassState {
  lockedBlocks: (Uint8Array | null)[];
  totalErrors: number;
  totalErasures: number;
  softErasureTriggered: boolean;
  adaptiveEqualizerUsed: boolean;
  deconvolutionUsed: boolean;
}

function tryUnlockBlocksFromSymbols(
  symbols: Uint8Array,
  symConfidences: Float32Array,
  bitsPerCell: number,
  rsPlan: RsBlockPlan,
  state: RsPassState
): number {
  const { bytes, byteConfidences } = symbolsToBytesWithConfidence(
    symbols,
    symConfidences,
    bitsPerCell,
    rsPlan.totalRawBytes
  );
  const { blockData, blockConf } = deinterleaveToBlocks(bytes, byteConfidences, rsPlan);

  let remaining = 0;
  for (let b = 0; b < rsPlan.blockCount; b++) {
    if (state.lockedBlocks[b] !== null) continue;
    const res = rsDecodeSoft(blockData[b], blockConf[b], rsPlan.parityLengths[b]);
    if (res.ok) {
      state.lockedBlocks[b] = res.data;
      state.totalErrors += res.errorsCorrected;
      state.totalErasures += res.erasuresCorrected;
      if (res.usedSoftErasures) state.softErasureTriggered = true;
    } else {
      remaining++;
    }
  }
  return remaining;
}

/** Runs Pass 0 (Direct) -> Pass 1 (Self-Adaptive Equalizer) -> Pass 2 (2D ISI Deconv + Equalizer) */
function runMultiPassDecode(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  header: Q64Header,
  rsPlan: RsBlockPlan,
  state: RsPassState
): { remaining: number; directConfidences: Float32Array } {
  const N = header.gridSize;
  const layout = getGridLayout(N);
  const cons = CONSTELLATIONS[header.tier];
  const M = layout.rawDataCount;
  const mask = createSymbolMask(N, header.tier, M);

  // Extract logical-order calibrated linear arrays
  const linR = new Float64Array(M);
  const linG = new Float64Array(M);
  const linB = new Float64Array(M);
  const symbols0 = new Uint8Array(M);
  const conf0 = new Float32Array(M);

  for (let i = 0; i < M; i++) {
    const phys = layout.interleavedDataIndices[i];
    const r = gridR[phys];
    const g = gridG[phys];
    const b = gridB[phys];
    linR[i] = r;
    linG[i] = g;
    linB[i] = b;
    const demod = demodulateOptical([r, g, b], header.tier);
    symbols0[i] = demod.symbol ^ mask[i];
    conf0[i] = demod.confidence;
  }

  // Pass 0: Fast Direct Optical Demodulation
  let remaining = tryUnlockBlocksFromSymbols(symbols0, conf0, cons.bitsPerCell, rsPlan, state);
  if (remaining === 0) return { remaining: 0, directConfidences: conf0 };

  // Pass 1: Self-Adaptive Channel / Constellation Equalizer (cancels HDR curve & monitor color profile!)
  const prevRem1 = remaining;
  const adap1 = demodulateAdaptive(linR, linG, linB, header.tier, mask);
  remaining = tryUnlockBlocksFromSymbols(
    adap1.symbols,
    adap1.confidences,
    cons.bitsPerCell,
    rsPlan,
    state
  );
  if (remaining < prevRem1) state.adaptiveEqualizerUsed = true;
  if (remaining === 0) return { remaining: 0, directConfidences: adap1.confidences };

  // Pass 2: 2D Neighbor ISI Deconvolution + Direct & Adaptive Equalizer (cancels lens PSF blur & pixel bleed!)
  for (const alpha of [0.28, 0.48, 0.72]) {
    const prevRem = remaining;
    const decv = apply2DDeconvolution(gridR, gridG, gridB, N, layout.interleavedDataIndices, alpha);
    const symsD = new Uint8Array(M);
    const confD = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const d = demodulateOptical([decv.linR[i], decv.linG[i], decv.linB[i]], header.tier);
      symsD[i] = d.symbol ^ mask[i];
      confD[i] = d.confidence;
    }
    remaining = tryUnlockBlocksFromSymbols(symsD, confD, cons.bitsPerCell, rsPlan, state);
    if (remaining < prevRem) state.deconvolutionUsed = true;
    if (remaining === 0) return { remaining: 0, directConfidences: confD };

    const prevRem2 = remaining;
    const adapD = demodulateAdaptive(decv.linR, decv.linG, decv.linB, header.tier, mask);
    remaining = tryUnlockBlocksFromSymbols(
      adapD.symbols,
      adapD.confidences,
      cons.bitsPerCell,
      rsPlan,
      state
    );
    if (remaining < prevRem2) {
      state.deconvolutionUsed = true;
      state.adaptiveEqualizerUsed = true;
    }
    if (remaining === 0) return { remaining: 0, directConfidences: adapD.confidences };
  }

  return { remaining, directConfidences: conf0 };
}

function finalizeDecodedPayload(
  header: Q64Header,
  rsPlan: RsBlockPlan,
  lockedBlocks: (Uint8Array | null)[],
  telemetry: DecodeTelemetry
): DecodeResult {
  const recoveredNet = new Uint8Array(rsPlan.totalNetBytes);
  let outOffset = 0;
  for (let b = 0; b < rsPlan.blockCount; b++) {
    recoveredNet.set(lockedBlocks[b]!, outOffset);
    outOffset += rsPlan.dataLengths[b];
  }

  if (header.mode === 'fountain-packet') {
    const chunkSize = rsPlan.totalNetBytes;
    const totalFileBytes = header.payloadLen;
    const totalChunks = Math.max(1, Math.ceil(totalFileBytes / chunkSize));
    const streamId = (header.metaA >>> 16) & 0xffff;
    const packetIndex = header.metaA & 0xffff;
    const pkt: DecodedFountainPacket = {
      kind: 'fountain-packet',
      streamId,
      packetIndex,
      totalChunks,
      chunkSize,
      totalFileBytes,
      fileCrc16: header.metaB,
      data: recoveredNet.slice(0, chunkSize),
    };
    return {
      ok: true,
      header,
      payload: pkt,
      telemetry: { ...telemetry, crcValid: true },
    };
  }

  if (header.payloadLen > recoveredNet.length) {
    return {
      ok: false,
      error: `손상된 페이로드 길이 (${header.payloadLen} > ${recoveredNet.length})`,
      header,
      telemetry,
    };
  }

  const compressedSlice = recoveredNet.subarray(0, header.payloadLen);
  let rawBytes: Uint8Array;
  try {
    rawBytes = decompressPayload(compressedSlice, header.compression);
  } catch (e) {
    return {
      ok: false,
      error: `압축 해제 실패: ${e instanceof Error ? e.message : String(e)}`,
      header,
      telemetry,
    };
  }

  const computedCrc = crc32(rawBytes);
  const crcValid = computedCrc === header.metaA;
  telemetry.crcValid = crcValid;

  if (!crcValid) {
    return {
      ok: false,
      error: `CRC-32 무결성 검증 실패 (expected 0x${header.metaA.toString(16)}, got 0x${computedCrc.toString(16)})`,
      header,
      telemetry,
    };
  }

  let payload: DecodedStaticPayload;
  if (header.mode === 'static-file') {
    payload = unpackFileEnvelope(rawBytes);
  } else {
    payload = {
      kind: 'text',
      text: utf8Decode(rawBytes),
      bytes: rawBytes,
    };
  }

  return { ok: true, header, payload, telemetry };
}

/**
 * Real-Time Multi-Frame Static Optical Fusion Engine for Live Camera Scanning.
 *
 * When a user holds a phone camera over a dense static Q64 code (especially Q64 64-color on a screen):
 *  1. Permanently locks every RS block that cleanly decodes in ANY individual frame.
 *  2. Coherently averages calibrated linear RGB across consecutive frames (up to 8 frames),
 *     yielding +6 to +9 dB SNR gain and washing out LCD moiré & hand micro-jitter!
 */
export class StaticOpticalFusion {
  private signature: string | null = null;
  private gridSize: GridSize = 64;
  private rsPlan: RsBlockPlan | null = null;
  private lockedBlocks: (Uint8Array | null)[] = [];
  private sumR: Float64Array | null = null;
  private sumG: Float64Array | null = null;
  private sumB: Float64Array | null = null;
  private frameCount = 0;

  public reset(): void {
    this.signature = null;
    this.rsPlan = null;
    this.lockedBlocks = [];
    this.sumR = null;
    this.sumG = null;
    this.sumB = null;
    this.frameCount = 0;
  }

  public clearLockedBlocks(): void {
    this.lockedBlocks = this.lockedBlocks.map(() => null);
  }

  public getProgress(): {
    active: boolean;
    frames: number;
    lockedBlocks: number;
    totalBlocks: number;
    snrGainDb: number;
  } {
    const total = this.rsPlan?.blockCount ?? 0;
    const locked = this.lockedBlocks.filter((b) => b !== null).length;
    return {
      active: this.signature !== null && total > 0,
      frames: this.frameCount,
      lockedBlocks: locked,
      totalBlocks: total,
      snrGainDb: this.frameCount > 1 ? 10 * Math.log10(this.frameCount) : 0,
    };
  }

  /** Feeds a single live camera frame into the temporal fusion engine and returns combined DecodeResult */
  public processFrame(img: RawImage): DecodeResult {
    return decodeQ64Internal(img, this);
  }

  /** @internal */
  public _fuseAndDecode(
    header: Q64Header,
    rsPlan: RsBlockPlan,
    gridR: Float64Array,
    gridG: Float64Array,
    gridB: Float64Array,
    state: RsPassState
  ): { remaining: number; framesFused: number } {
    if (header.mode === 'fountain-packet') {
      // Fountain packets change every frame; never average across different droplets!
      const res = runMultiPassDecode(gridR, gridG, gridB, header, rsPlan, state);
      return { remaining: res.remaining, framesFused: 1 };
    }

    const sig = `${header.gridSize}-${header.tier}-${header.ecc}-${header.payloadLen}-${header.metaA}`;
    if (this.signature !== sig) {
      this.signature = sig;
      this.gridSize = header.gridSize;
      this.rsPlan = rsPlan;
      this.lockedBlocks = new Array(rsPlan.blockCount).fill(null);
      const len = header.gridSize * header.gridSize;
      this.sumR = new Float64Array(len);
      this.sumG = new Float64Array(len);
      this.sumB = new Float64Array(len);
      this.frameCount = 0;
    }

    // Carry forward previously locked blocks
    for (let b = 0; b < rsPlan.blockCount; b++) {
      if (this.lockedBlocks[b] !== null) {
        state.lockedBlocks[b] = this.lockedBlocks[b];
      }
    }

    // First try unlocking new blocks from the fresh individual frame
    let singleRes = runMultiPassDecode(gridR, gridG, gridB, header, rsPlan, state);

    // Save newly locked blocks
    for (let b = 0; b < rsPlan.blockCount; b++) {
      if (state.lockedBlocks[b] !== null) {
        this.lockedBlocks[b] = state.lockedBlocks[b];
      }
    }

    // Coherently accumulate calibrated linear RGB (exponentially capped sliding window of 8 frames)
    const len = this.gridSize * this.gridSize;
    if (this.frameCount >= 8) {
      const decay = 7 / 8;
      for (let i = 0; i < len; i++) {
        this.sumR![i] = this.sumR![i] * decay + gridR[i];
        this.sumG![i] = this.sumG![i] * decay + gridG[i];
        this.sumB![i] = this.sumB![i] * decay + gridB[i];
      }
    } else {
      for (let i = 0; i < len; i++) {
        this.sumR![i] += gridR[i];
        this.sumG![i] += gridG[i];
        this.sumB![i] += gridB[i];
      }
      this.frameCount++;
    }

    if (singleRes.remaining === 0) {
      return { remaining: 0, framesFused: this.frameCount };
    }

    // Run Multi-Pass Decode on the Coherent Multi-Frame Super-Grid (+3 to +9 dB SNR!)
    if (this.frameCount >= 2) {
      const inv = 1 / this.frameCount;
      const avgR = new Float64Array(len);
      const avgG = new Float64Array(len);
      const avgB = new Float64Array(len);
      for (let i = 0; i < len; i++) {
        avgR[i] = this.sumR![i] * inv;
        avgG[i] = this.sumG![i] * inv;
        avgB[i] = this.sumB![i] * inv;
      }
      const fusedRes = runMultiPassDecode(avgR, avgG, avgB, header, rsPlan, state);
      for (let b = 0; b < rsPlan.blockCount; b++) {
        if (state.lockedBlocks[b] !== null) {
          this.lockedBlocks[b] = state.lockedBlocks[b];
        }
      }
      return { remaining: fusedRes.remaining, framesFused: this.frameCount };
    }

    return { remaining: singleRes.remaining, framesFused: this.frameCount };
  }
}

function decodeQ64Internal(img: RawImage, fusion?: StaticOpticalFusion): DecodeResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const locked = lockQ64Geometry(img);
  if (!locked) {
    return {
      ok: false,
      error: 'Q64 파인더 패턴 또는 보호 헤더를 찾지 못했습니다. 4개 모서리가 모두 보이도록 맞춰주세요.',
    };
  }

  const { header, homography, corners, rotationDeg, headerSource, headerErrorsCorrected } = locked;
  const N = header.gridSize;
  const layout = getGridLayout(N);
  const sampler = createHomographyCellSampler(img, homography);

  // Build spatially-varying local color & micro-mesh calibration field from distributed 2x3 micro-pilots
  const calField = buildCalibrationField(layout, sampler, true);

  // Calibrate full NxN grid (needed both for data cells and for 2D neighbor ISI deconvolution!)
  const gridR = new Float64Array(N * N);
  const gridG = new Float64Array(N * N);
  const gridB = new Float64Array(N * N);
  const confidenceMap = new Float32Array(N * N);
  confidenceMap.fill(1.0);

  const M = layout.rawDataCount;
  const sampleStride = Math.max(1, Math.floor(M / 480));
  const constellationSamples: ConstellationSample[] = [];
  let confSum = 0;

  // Map data cells cleanly for HUD samples while populating full grid
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const phys = r * N + c;
      const { rawLab, calibratedLab, calibratedLinear } = calibrateCellColor(calField, r, c, sampler);
      gridR[phys] = calibratedLinear[0];
      gridG[phys] = calibratedLinear[1];
      gridB[phys] = calibratedLinear[2];

      if (layout.roles[phys] === 0) {
        const demod = demodulateOptical(calibratedLinear, header.tier);
        confidenceMap[phys] = demod.confidence;
        confSum += demod.confidence;
        if (phys % sampleStride === 0 && constellationSamples.length < 480) {
          constellationSamples.push({
            rawLab,
            calibratedLab,
            symbol: demod.symbol,
            confidence: demod.confidence,
          });
        }
      }
    }
  }

  const capacity = getCapacityBreakdown(N, header.tier, header.ecc);
  const rsPlan = planRsBlocks(capacity.rawCapacityBytes, header.ecc);
  const state: RsPassState = {
    lockedBlocks: new Array(rsPlan.blockCount).fill(null),
    totalErrors: 0,
    totalErasures: 0,
    softErasureTriggered: false,
    adaptiveEqualizerUsed: false,
    deconvolutionUsed: false,
  };

  let remaining: number;
  let temporalFramesFused = 1;

  if (fusion) {
    const f = fusion._fuseAndDecode(header, rsPlan, gridR, gridG, gridB, state);
    remaining = f.remaining;
    temporalFramesFused = f.framesFused;
  } else {
    const res = runMultiPassDecode(gridR, gridG, gridB, header, rsPlan, state);
    remaining = res.remaining;
  }

  const decodeMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  const recoveredBlocks = rsPlan.blockCount - remaining;

  const baseTelemetry: DecodeTelemetry = {
    decodeMs,
    detectedCorners: corners,
    rotationDeg,
    headerSource,
    headerErrorsCorrected,
    pilotsTotal: calField.patches.length,
    pilotsHealthy: calField.healthyPatches.length,
    pilotSamples: calField.samples,
    constellationSamples,
    confidenceMap,
    avgConfidence: confSum / Math.max(1, M),
    rsBlocksTotal: rsPlan.blockCount,
    rsBlocksRecovered: recoveredBlocks,
    rsErrorsCorrected: state.totalErrors,
    rsErasuresCorrected: state.totalErasures,
    softErasureTriggered: state.softErasureTriggered,
    adaptiveEqualizerUsed: state.adaptiveEqualizerUsed,
    deconvolutionUsed: state.deconvolutionUsed,
    temporalFramesFused,
    crcValid: false,
  };

  if (remaining > 0) {
    return {
      ok: false,
      error:
        temporalFramesFused > 1
          ? `광학 누적 스캔 중 (${recoveredBlocks}/${rsPlan.blockCount} 블록 잠금 · ${temporalFramesFused}프레임 합성). 화면을 흔들지 말고 1초만 유지하거나 밝은 배경/Q16 모드를 써보세요.`
          : `Reed-Solomon 오류정정 한계 초과 (${remaining}/${rsPlan.blockCount} 블록 복구 실패). 카메라를 조금 더 가까이 대거나 Q16/Q32 또는 높은 ECC를 사용해보세요.`,
      header,
      telemetry: baseTelemetry,
    };
  }

  const finalized = finalizeDecodedPayload(header, rsPlan, state.lockedBlocks, baseTelemetry);
  // Safety guard: if CRC-32 / decompression ever rejects a fused result, clear cached blocks (keep coherent RGB average!)
  if (!finalized.ok && fusion) {
    fusion.clearLockedBlocks();
  }
  return finalized;
}

/**
 * Decodes a single static or fountain RGBA image frame (upload, stress test, or single shot).
 */
export function decodeQ64ImageData(img: RawImage): DecodeResult {
  return decodeQ64Internal(img);
}
