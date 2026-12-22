/**
 * Q64 v2.0 End-to-End Optical Decoder:
 *  - Q8 / Q16:  Soft-Erasure Reed-Solomon (GF(256)) + Multi-Pass Equalizer + 2D ISI Deconvolution
 *  - Q32:       Max-Log-MAP Bit-Level LLR + DVB-S2 Layered Soft-Decision IRA-LDPC + Multi-Frame LLR MRC
 *  - Q64:       Imai–Hirakawa Multilevel Coding & Multistage Decoding (MLC-MSD) Dual IRA-LDPC
 *               * Stage 1: Q8-grade MSB Plane locks with light LDPC -> reveals exact octant of every cell!
 *               * Stage 2: Exact conditional quadrant medians (t01, t23) + Heavy Layered IRA-LDPC + Multi-Frame MRC!
 */

import { buildCalibrationField, calibrateCellColor } from './calibration';
import { decompressPayload, unpackFileEnvelope, utf8Decode } from './compression';
import { encodeLdpcBitStream, type RawImage } from './encoder';
import { crc32 } from './gf256';
import {
  createSymbolMask,
  getCapacityBreakdown,
  getEccSchemeForTier,
  getGridLayout,
  planQ32LdpcBlocks,
  planQ64MlcBlocks,
  planRsBlocks,
  type RsBlockPlan,
} from './layout';
import {
  bitsToBytes,
  getIraLdpcCode,
  ldpcDecodeLlr,
  normalizeLlrs,
  type LdpcBlockPlan,
} from './ldpc';
import {
  computeMaxLogMapBitLlrs,
  CONSTELLATIONS,
  demodulateOptical,
  linearToOpticalCoord,
} from './oklab';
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

/** 2D Zero-Forcing Neighbor ISI Deconvolution over calibrated NxN linear grid */
function apply2DDeconvolutionGrid(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  N: GridSize,
  alpha: number
): { gR: Float64Array; gG: Float64Array; gB: Float64Array } {
  const len = N * N;
  const gR = new Float64Array(len);
  const gG = new Float64Array(len);
  const gB = new Float64Array(len);

  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      const phys = r * N + c;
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
      gR[phys] = Math.max(0, Math.min(1.15, gridR[phys] + alpha * (gridR[phys] - sr * inv)));
      gG[phys] = Math.max(0, Math.min(1.15, gridG[phys] + alpha * (gridG[phys] - sg * inv)));
      gB[phys] = Math.max(0, Math.min(1.15, gridB[phys] + alpha * (gridB[phys] - sb * inv)));
    }
  }
  return { gR, gG, gB };
}

/** Damped 3D K-Means adaptation in Toe-Stabilized Optical Space for Q8/Q16/Q32 */
function adapt3DCenters(
  uPts: [number, number, number][],
  tier: ColorTier
): [number, number, number][] {
  const cons = CONSTELLATIONS[tier];
  const K = cons.size;
  const M = uPts.length;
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
    for (let k = 0; k < K; k++) {
      if (cnt[k] >= 6) {
        const ideal = cons.opticalCoords[k];
        centers[k] = [
          (sx[k] / cnt[k]) * 0.74 + ideal[0] * 0.26,
          (sy[k] / cnt[k]) * 0.74 + ideal[1] * 0.26,
          (sz[k] / cnt[k]) * 0.74 + ideal[2] * 0.26,
        ];
      }
    }
  }
  return centers;
}

/** Computes median and robust MAD spread of a numeric list */
function medianAndSpread(vals: number[]): { median: number; spread: number } {
  if (vals.length === 0) return { median: 0.5, spread: 0.15 };
  vals.sort((a, b) => a - b);
  const n = vals.length;
  const median = vals[Math.floor(n * 0.5)];
  const p25 = vals[Math.floor(n * 0.25)];
  const p75 = vals[Math.floor(n * 0.75)];
  const spread = Math.max(0.03, (p75 - p25) * 0.75);
  return { median, spread };
}

/** De-interleaves flat LLR stream across LDPC blocks and attempts to unlock all unlocked blocks */
function decodeLdpcStream(
  llrStream: Float32Array,
  plan: LdpcBlockPlan,
  lockedBlocks: (Uint8Array | null)[],
  stats: { errorsCorrected: number; iterations: number }
): number {
  const blockLlrs: Float32Array[] = plan.blockLengths.map((len) => new Float32Array(len));
  const maxLen = Math.max(...plan.blockLengths);
  let rIdx = 0;
  for (let pos = 0; pos < maxLen; pos++) {
    for (let b = 0; b < plan.blockCount; b++) {
      if (pos < plan.blockLengths[b]) {
        blockLlrs[b][pos] = llrStream[rIdx++];
      }
    }
  }

  let remaining = 0;
  for (let b = 0; b < plan.blockCount; b++) {
    if (lockedBlocks[b] !== null) continue;
    const code = getIraLdpcCode(plan.infoBitsPerBlock[b], plan.parityBitsPerBlock[b]);
    const res = ldpcDecodeLlr(code, blockLlrs[b], 38);
    stats.iterations = Math.max(stats.iterations, res.iterations);
    if (res.ok) {
      lockedBlocks[b] = bitsToBytes(res.bits);
      stats.errorsCorrected += res.bitFlipsCorrected;
    } else {
      remaining++;
    }
  }
  return remaining;
}

function assembleLockedBytes(lockedBlocks: (Uint8Array | null)[]): Uint8Array {
  let total = 0;
  for (const b of lockedBlocks) total += b!.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const b of lockedBlocks) {
    out.set(b!, off);
    off += b!.length;
  }
  return out;
}

/** Builds Stage-1 MSB LLR stream (3 bits/cell: R_msb, G_msb, B_msb) using global or 2x2 quadrant medians */
function computeQ64MsbLlrs(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  N: GridSize,
  indices: Int32Array,
  mask: Uint8Array,
  useQuadrants: boolean
): Float32Array {
  const M = indices.length;
  const uR = new Float32Array(M);
  const uG = new Float32Array(M);
  const uB = new Float32Array(M);
  const quads = new Uint8Array(M);
  const half = N >> 1;

  const qCount = useQuadrants && N >= 64 ? 4 : 1;
  const bucketR: number[][] = Array.from({ length: qCount }, () => []);
  const bucketG: number[][] = Array.from({ length: qCount }, () => []);
  const bucketB: number[][] = Array.from({ length: qCount }, () => []);

  for (let i = 0; i < M; i++) {
    const phys = indices[i];
    const u = linearToOpticalCoord(gridR[phys], gridG[phys], gridB[phys]);
    uR[i] = u[0];
    uG[i] = u[1];
    uB[i] = u[2];
    let q = 0;
    if (qCount === 4) {
      const r = Math.floor(phys / N);
      const c = phys % N;
      q = (r >= half ? 2 : 0) + (c >= half ? 1 : 0);
    }
    quads[i] = q;
    bucketR[q].push(u[0]);
    bucketG[q].push(u[1]);
    bucketB[q].push(u[2]);
  }

  const statR = bucketR.map(medianAndSpread);
  const statG = bucketG.map(medianAndSpread);
  const statB = bucketB.map(medianAndSpread);

  const out = new Float32Array(M * 3);
  for (let i = 0; i < M; i++) {
    const q = quads[i];
    const m = mask[i];
    // Raw LLR > 0 favors MSB=0 (u < median), < 0 favors MSB=1 (u > median)
    let lr = (statR[q].median - uR[i]) / statR[q].spread;
    let lg = (statG[q].median - uG[i]) / statG[q].spread;
    let lb = (statB[q].median - uB[i]) / statB[q].spread;
    if ((m >>> 5) & 1) lr = -lr;
    if ((m >>> 4) & 1) lg = -lg;
    if ((m >>> 3) & 1) lb = -lb;
    out[i * 3 + 0] = lr;
    out[i * 3 + 1] = lg;
    out[i * 3 + 2] = lb;
  }
  return normalizeLlrs(out);
}

/**
 * Builds Stage-2 Conditional LSB LLR stream (3 bits/cell: R_lsb, G_lsb, B_lsb)
 * using 100%-EXACT decoded Stage-1 MSB bits!
 * Splits every channel into exact known (MSB=0 -> [0 vs 114]) and (MSB=1 -> [184 vs 255]) binary populations
 * per spatial quadrant — completely eliminating HDR highlight roll-off & color tint bias!
 */
function computeQ64ConditionalLsbLlrs(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  N: GridSize,
  indices: Int32Array,
  mask: Uint8Array,
  msbCodeBits: Uint8Array,
  useQuadrants: boolean
): { llr: Float32Array; cellConfidences: Float32Array } {
  const M = indices.length;
  const uR = new Float32Array(M);
  const uG = new Float32Array(M);
  const uB = new Float32Array(M);
  const quads = new Uint8Array(M);
  const half = N >> 1;

  const qCount = useQuadrants && N >= 64 ? 4 : 1;
  // Separate buckets per quadrant AND per known physical MSB state (0 vs 1)
  const bR0: number[][] = Array.from({ length: qCount }, () => []);
  const bR1: number[][] = Array.from({ length: qCount }, () => []);
  const bG0: number[][] = Array.from({ length: qCount }, () => []);
  const bG1: number[][] = Array.from({ length: qCount }, () => []);
  const bB0: number[][] = Array.from({ length: qCount }, () => []);
  const bB1: number[][] = Array.from({ length: qCount }, () => []);

  const physMsbR = new Uint8Array(M);
  const physMsbG = new Uint8Array(M);
  const physMsbB = new Uint8Array(M);

  for (let i = 0; i < M; i++) {
    const phys = indices[i];
    const u = linearToOpticalCoord(gridR[phys], gridG[phys], gridB[phys]);
    uR[i] = u[0];
    uG[i] = u[1];
    uB[i] = u[2];
    const m = mask[i];
    const rM = msbCodeBits[i * 3 + 0] ^ ((m >>> 5) & 1);
    const gM = msbCodeBits[i * 3 + 1] ^ ((m >>> 4) & 1);
    const bM = msbCodeBits[i * 3 + 2] ^ ((m >>> 3) & 1);
    physMsbR[i] = rM;
    physMsbG[i] = gM;
    physMsbB[i] = bM;

    let q = 0;
    if (qCount === 4) {
      const r = Math.floor(phys / N);
      const c = phys % N;
      q = (r >= half ? 2 : 0) + (c >= half ? 1 : 0);
    }
    quads[i] = q;
    if (rM === 0) bR0[q].push(u[0]); else bR1[q].push(u[0]);
    if (gM === 0) bG0[q].push(u[1]); else bG1[q].push(u[1]);
    if (bM === 0) bB0[q].push(u[2]); else bB1[q].push(u[2]);
  }

  const sR0 = bR0.map(medianAndSpread), sR1 = bR1.map(medianAndSpread);
  const sG0 = bG0.map(medianAndSpread), sG1 = bG1.map(medianAndSpread);
  const sB0 = bB0.map(medianAndSpread), sB1 = bB1.map(medianAndSpread);

  const out = new Float32Array(M * 3);
  const cellConfidences = new Float32Array(M);

  for (let i = 0; i < M; i++) {
    const q = quads[i];
    const m = mask[i];
    const stR = physMsbR[i] === 0 ? sR0[q] : sR1[q];
    const stG = physMsbG[i] === 0 ? sG0[q] : sG1[q];
    const stB = physMsbB[i] === 0 ? sB0[q] : sB1[q];

    let lr = (stR.median - uR[i]) / stR.spread;
    let lg = (stG.median - uG[i]) / stG.spread;
    let lb = (stB.median - uB[i]) / stB.spread;
    const minAbs = Math.min(Math.abs(lr), Math.abs(lg), Math.abs(lb));
    cellConfidences[i] = Math.max(0, Math.min(1, minAbs / (minAbs + 0.65)));

    if ((m >>> 2) & 1) lr = -lr;
    if ((m >>> 1) & 1) lg = -lg;
    if (m & 1) lb = -lb;

    out[i * 3 + 0] = lr;
    out[i * 3 + 1] = lg;
    out[i * 3 + 2] = lb;
  }

  return { llr: normalizeLlrs(out), cellConfidences };
}

/** Computes Max-Log-MAP bit LLRs for Q32 (5 bits/cell) with optional adapted 3D centers */
function computeQ32BitLlrs(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  indices: Int32Array,
  mask: Uint8Array,
  adaptCenters: boolean
): { llr: Float32Array; cellConfidences: Float32Array } {
  const M = indices.length;
  const uPts: [number, number, number][] = new Array(M);
  for (let i = 0; i < M; i++) {
    const phys = indices[i];
    uPts[i] = linearToOpticalCoord(gridR[phys], gridG[phys], gridB[phys]);
  }
  const centers = adaptCenters ? adapt3DCenters(uPts, 'Q32') : CONSTELLATIONS.Q32.opticalCoords;
  const llr = new Float32Array(M * 5);
  const cellConfidences = new Float32Array(M);
  for (let i = 0; i < M; i++) {
    cellConfidences[i] = computeMaxLogMapBitLlrs(uPts[i], centers, 5, llr, i * 5, mask[i]);
  }
  return { llr: normalizeLlrs(llr), cellConfidences };
}

interface UnifiedDecodeState {
  // RS state (Q8 / Q16)
  rsLocked: (Uint8Array | null)[];
  // Q32 LDPC state
  q32Locked: (Uint8Array | null)[];
  // Q64 MLC-MSD state
  msbLocked: (Uint8Array | null)[];
  lsbLocked: (Uint8Array | null)[];
  msbCodeBits: Uint8Array | null;
  // Shared telemetry
  totalErrors: number;
  totalErasures: number;
  ldpcIterations: number;
  softErasureTriggered: boolean;
  adaptiveEqualizerUsed: boolean;
  deconvolutionUsed: boolean;
  updatedConfidences: Float32Array | null;
}

function tryUnlockRsFromSymbols(
  symbols: Uint8Array,
  symConfidences: Float32Array,
  bitsPerCell: number,
  rsPlan: RsBlockPlan,
  state: UnifiedDecodeState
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
    if (state.rsLocked[b] !== null) continue;
    const res = rsDecodeSoft(blockData[b], blockConf[b], rsPlan.parityLengths[b]);
    if (res.ok) {
      state.rsLocked[b] = res.data;
      state.totalErrors += res.errorsCorrected;
      state.totalErasures += res.erasuresCorrected;
      if (res.usedSoftErasures) state.softErasureTriggered = true;
    } else {
      remaining++;
    }
  }
  return remaining;
}

/** Multi-pass RS decoder for Q8 / Q16 */
function runRsMultiPass(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  header: Q64Header,
  rsPlan: RsBlockPlan,
  state: UnifiedDecodeState
): number {
  const N = header.gridSize;
  const layout = getGridLayout(N);
  const cons = CONSTELLATIONS[header.tier];
  const M = layout.rawDataCount;
  const mask = createSymbolMask(N, header.tier, M);

  const runOnGrid = (gR: Float64Array, gG: Float64Array, gB: Float64Array, isDeconv: boolean): number => {
    const uPts: [number, number, number][] = new Array(M);
    const syms0 = new Uint8Array(M);
    const conf0 = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const phys = layout.interleavedDataIndices[i];
      uPts[i] = linearToOpticalCoord(gR[phys], gG[phys], gB[phys]);
      const d = demodulateOptical([gR[phys], gG[phys], gB[phys]], header.tier);
      syms0[i] = d.symbol ^ mask[i];
      conf0[i] = d.confidence;
    }

    let rem = tryUnlockRsFromSymbols(syms0, conf0, cons.bitsPerCell, rsPlan, state);
    if (isDeconv && rem < rsPlan.blockCount) state.deconvolutionUsed = true;
    if (rem === 0) {
      state.updatedConfidences = conf0;
      return 0;
    }

    // Adapted 3D EM centers
    const prevRem = rem;
    const centers = adapt3DCenters(uPts, header.tier);
    const syms1 = new Uint8Array(M);
    const conf1 = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const u = uPts[i];
      let best = 0;
      let d1sq = Infinity;
      let d2sq = Infinity;
      for (let k = 0; k < centers.length; k++) {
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
      syms1[i] = best ^ mask[i];
      conf1[i] = Math.max(0, Math.min(1, (d2 - d1) / (d2 + 1e-4)));
    }
    rem = tryUnlockRsFromSymbols(syms1, conf1, cons.bitsPerCell, rsPlan, state);
    if (rem < prevRem) {
      state.adaptiveEqualizerUsed = true;
      if (isDeconv) state.deconvolutionUsed = true;
    }
    if (rem === 0) state.updatedConfidences = conf1;
    return rem;
  };

  let rem = runOnGrid(gridR, gridG, gridB, false);
  if (rem === 0) return 0;

  for (const alpha of [0.28, 0.48]) {
    const d = apply2DDeconvolutionGrid(gridR, gridG, gridB, N, alpha);
    rem = runOnGrid(d.gR, d.gG, d.gB, true);
    if (rem === 0) return 0;
  }
  return rem;
}

/** Multi-pass Soft-Decision Layered IRA-LDPC decoder for Q32 */
function runQ32LdpcMultiPass(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  header: Q64Header,
  ldpcPlan: LdpcBlockPlan,
  state: UnifiedDecodeState,
  accLlr?: Float32Array
): { remaining: number; freshLlr: Float32Array } {
  const N = header.gridSize;
  const layout = getGridLayout(N);
  const M = layout.rawDataCount;
  const mask = createSymbolMask(N, 'Q32', M);
  const stats = { errorsCorrected: 0, iterations: 0 };

  // Pass 0: Direct Max-Log-MAP LLR
  const p0 = computeQ32BitLlrs(gridR, gridG, gridB, layout.interleavedDataIndices, mask, false);
  let rem = decodeLdpcStream(p0.llr, ldpcPlan, state.q32Locked, stats);
  state.totalErrors += stats.errorsCorrected;
  state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
  if (rem === 0) {
    state.updatedConfidences = p0.cellConfidences;
    return { remaining: 0, freshLlr: p0.llr };
  }

  // Pass 1: Self-Adaptive 3D EM Centers -> Max-Log-MAP LLR
  const p1 = computeQ32BitLlrs(gridR, gridG, gridB, layout.interleavedDataIndices, mask, true);
  stats.errorsCorrected = 0;
  const prevRem = rem;
  rem = decodeLdpcStream(p1.llr, ldpcPlan, state.q32Locked, stats);
  state.totalErrors += stats.errorsCorrected;
  state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
  if (rem < prevRem) state.adaptiveEqualizerUsed = true;
  if (rem === 0) {
    state.updatedConfidences = p1.cellConfidences;
    return { remaining: 0, freshLlr: p1.llr };
  }

  // Optional Bayes-Optimal Multi-Frame LLR MRC combining!
  if (accLlr) {
    for (let i = 0; i < accLlr.length; i++) accLlr[i] += p1.llr[i];
    stats.errorsCorrected = 0;
    rem = decodeLdpcStream(accLlr, ldpcPlan, state.q32Locked, stats);
    state.totalErrors += stats.errorsCorrected;
    state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
    if (rem === 0) {
      state.updatedConfidences = p1.cellConfidences;
      return { remaining: 0, freshLlr: p1.llr };
    }
  }

  // Pass 2: 2D ISI Deconvolution + Adapted Max-Log-MAP LLR
  for (const alpha of [0.28, 0.48]) {
    const d = apply2DDeconvolutionGrid(gridR, gridG, gridB, N, alpha);
    const pd = computeQ32BitLlrs(d.gR, d.gG, d.gB, layout.interleavedDataIndices, mask, true);
    stats.errorsCorrected = 0;
    const prevR = rem;
    rem = decodeLdpcStream(pd.llr, ldpcPlan, state.q32Locked, stats);
    state.totalErrors += stats.errorsCorrected;
    state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
    if (rem < prevR) {
      state.deconvolutionUsed = true;
      state.adaptiveEqualizerUsed = true;
    }
    if (rem === 0) {
      state.updatedConfidences = pd.cellConfidences;
      return { remaining: 0, freshLlr: pd.llr };
    }
  }

  return { remaining: rem, freshLlr: p1.llr };
}

/**
 * Two-Stage Imai–Hirakawa Multistage Decoder (MLC-MSD) for Q64 (64 colors, 6 bits/cell):
 *  - Stage 1: Decodes Q8-grade MSB Plane (3 bits/cell) with light IRA-LDPC -> 100% known octants!
 *  - Stage 2: Uses exact decoded MSB bits to compute conditional quadrant medians (t01, t23)
 *             and decodes LSB Plane (3 bits/cell) with heavy Layered IRA-LDPC + Multi-Frame MRC!
 */
function runQ64MlcMultiPass(
  gridR: Float64Array,
  gridG: Float64Array,
  gridB: Float64Array,
  header: Q64Header,
  state: UnifiedDecodeState,
  accMsbLlr?: Float32Array,
  accLsbLlr?: Float32Array
): { remainingTotal: number; msbDone: boolean } {
  const N = header.gridSize;
  const layout = getGridLayout(N);
  const M = layout.rawDataCount;
  const mask = createSymbolMask(N, 'Q64', M);
  const mlc = planQ64MlcBlocks(M, header.ecc);
  const stats = { errorsCorrected: 0, iterations: 0 };

  // --- STAGE 1: Decode Rock-Solid MSB Plane (Q8-grade octant) ---
  let msbRem = state.msbLocked.filter((b) => b === null).length;
  if (msbRem > 0) {
    const msbLlrGlobal = computeQ64MsbLlrs(gridR, gridG, gridB, N, layout.interleavedDataIndices, mask, false);
    msbRem = decodeLdpcStream(msbLlrGlobal, mlc.msbPlan, state.msbLocked, stats);
    state.totalErrors += stats.errorsCorrected;
    state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);

    if (msbRem > 0) {
      const msbLlrQuad = computeQ64MsbLlrs(gridR, gridG, gridB, N, layout.interleavedDataIndices, mask, true);
      stats.errorsCorrected = 0;
      msbRem = decodeLdpcStream(msbLlrQuad, mlc.msbPlan, state.msbLocked, stats);
      state.totalErrors += stats.errorsCorrected;
      state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
      if (msbRem === 0) state.adaptiveEqualizerUsed = true;

      if (msbRem > 0 && accMsbLlr) {
        for (let i = 0; i < accMsbLlr.length; i++) accMsbLlr[i] += msbLlrQuad[i];
        stats.errorsCorrected = 0;
        msbRem = decodeLdpcStream(accMsbLlr, mlc.msbPlan, state.msbLocked, stats);
        state.totalErrors += stats.errorsCorrected;
        state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
      }
    }

    if (msbRem > 0) {
      const d = apply2DDeconvolutionGrid(gridR, gridG, gridB, N, 0.35);
      const msbLlrD = computeQ64MsbLlrs(d.gR, d.gG, d.gB, N, layout.interleavedDataIndices, mask, true);
      stats.errorsCorrected = 0;
      msbRem = decodeLdpcStream(msbLlrD, mlc.msbPlan, state.msbLocked, stats);
      state.totalErrors += stats.errorsCorrected;
      state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
      if (msbRem === 0) state.deconvolutionUsed = true;
    }
  }

  if (msbRem > 0) {
    return { remainingTotal: msbRem + mlc.lsbPlan.blockCount, msbDone: false };
  }

  // Stage 1 succeeded! Re-encode exact MSB bytes to recover 100%-exact MSB coded bit of every single cell!
  if (!state.msbCodeBits) {
    const msbBytes = assembleLockedBytes(state.msbLocked);
    state.msbCodeBits = encodeLdpcBitStream(msbBytes, mlc.msbPlan);
  }

  // --- STAGE 2: Conditional Binary LSB Plane given 100%-Exact MSB ---
  let lsbRem = state.lsbLocked.filter((b) => b === null).length;
  if (lsbRem === 0) {
    return { remainingTotal: 0, msbDone: true };
  }

  // Pass 2A: Conditional Quadrant Medians (immune to glare gradients & smartphone HDR S-curves!)
  const lsbQuad = computeQ64ConditionalLsbLlrs(
    gridR,
    gridG,
    gridB,
    N,
    layout.interleavedDataIndices,
    mask,
    state.msbCodeBits,
    true
  );
  stats.errorsCorrected = 0;
  lsbRem = decodeLdpcStream(lsbQuad.llr, mlc.lsbPlan, state.lsbLocked, stats);
  state.totalErrors += stats.errorsCorrected;
  state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
  state.adaptiveEqualizerUsed = true;
  if (lsbRem === 0) {
    state.updatedConfidences = lsbQuad.cellConfidences;
    return { remainingTotal: 0, msbDone: true };
  }

  // Pass 2B: Conditional Global Medians (lower variance on small 48x48/64x64 grids!)
  const lsbGlob = computeQ64ConditionalLsbLlrs(
    gridR,
    gridG,
    gridB,
    N,
    layout.interleavedDataIndices,
    mask,
    state.msbCodeBits,
    false
  );
  stats.errorsCorrected = 0;
  lsbRem = decodeLdpcStream(lsbGlob.llr, mlc.lsbPlan, state.lsbLocked, stats);
  state.totalErrors += stats.errorsCorrected;
  state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
  if (lsbRem === 0) {
    state.updatedConfidences = lsbGlob.cellConfidences;
    return { remainingTotal: 0, msbDone: true };
  }

  // Pass 2C: Bayes-Optimal Multi-Frame LLR MRC Combining across camera frames!
  if (accLsbLlr) {
    for (let i = 0; i < accLsbLlr.length; i++) accLsbLlr[i] += lsbQuad.llr[i];
    stats.errorsCorrected = 0;
    lsbRem = decodeLdpcStream(accLsbLlr, mlc.lsbPlan, state.lsbLocked, stats);
    state.totalErrors += stats.errorsCorrected;
    state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
    if (lsbRem === 0) {
      state.updatedConfidences = lsbQuad.cellConfidences;
      return { remainingTotal: 0, msbDone: true };
    }
  }

  // Pass 2D: 2D Neighbor ISI Deconvolution + Conditional LSB Medians
  for (const alpha of [0.28, 0.48]) {
    const d = apply2DDeconvolutionGrid(gridR, gridG, gridB, N, alpha);
    const lsbD = computeQ64ConditionalLsbLlrs(
      d.gR,
      d.gG,
      d.gB,
      N,
      layout.interleavedDataIndices,
      mask,
      state.msbCodeBits,
      true
    );
    stats.errorsCorrected = 0;
    const prevR = lsbRem;
    lsbRem = decodeLdpcStream(lsbD.llr, mlc.lsbPlan, state.lsbLocked, stats);
    state.totalErrors += stats.errorsCorrected;
    state.ldpcIterations = Math.max(state.ldpcIterations, stats.iterations);
    if (lsbRem < prevR) state.deconvolutionUsed = true;
    if (lsbRem === 0) {
      state.updatedConfidences = lsbD.cellConfidences;
      return { remainingTotal: 0, msbDone: true };
    }
  }

  state.updatedConfidences = lsbQuad.cellConfidences;
  return { remainingTotal: lsbRem, msbDone: true };
}

function finalizeDecodedPayload(
  header: Q64Header,
  recoveredNet: Uint8Array,
  telemetry: DecodeTelemetry
): DecodeResult {
  if (header.mode === 'fountain-packet') {
    const chunkSize = recoveredNet.length;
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
 * Combines:
 *  - Permanent locking of every verified RS / LDPC block (and Q64 Stage-1 MSB plane!) across frames
 *  - Bayes-Optimal Multi-Frame Bit-LLR Maximum-Ratio Combining (MRC) for Q32 & Q64 LDPC
 *  - Coherent linear RGB averaging across up to 8 frames (+6 to +9 dB SNR, cancels LCD moiré!)
 */
export class StaticOpticalFusion {
  private signature: string | null = null;
  private gridSize: GridSize = 64;
  private totalBlocks = 0;

  private rsLocked: (Uint8Array | null)[] = [];
  private q32Locked: (Uint8Array | null)[] = [];
  private msbLocked: (Uint8Array | null)[] = [];
  private lsbLocked: (Uint8Array | null)[] = [];
  private msbCodeBits: Uint8Array | null = null;

  private accQ32Llr: Float32Array | null = null;
  private accMsbLlr: Float32Array | null = null;
  private accLsbLlr: Float32Array | null = null;

  private sumR: Float64Array | null = null;
  private sumG: Float64Array | null = null;
  private sumB: Float64Array | null = null;
  private frameCount = 0;

  public reset(): void {
    this.signature = null;
    this.totalBlocks = 0;
    this.rsLocked = [];
    this.q32Locked = [];
    this.msbLocked = [];
    this.lsbLocked = [];
    this.msbCodeBits = null;
    this.accQ32Llr = null;
    this.accMsbLlr = null;
    this.accLsbLlr = null;
    this.sumR = null;
    this.sumG = null;
    this.sumB = null;
    this.frameCount = 0;
  }

  public clearLockedBlocks(): void {
    this.rsLocked = this.rsLocked.map(() => null);
    this.q32Locked = this.q32Locked.map(() => null);
    this.msbLocked = this.msbLocked.map(() => null);
    this.lsbLocked = this.lsbLocked.map(() => null);
    this.msbCodeBits = null;
  }

  public getProgress(): {
    active: boolean;
    frames: number;
    lockedBlocks: number;
    totalBlocks: number;
    snrGainDb: number;
    msbLocked: boolean;
  } {
    const locked =
      this.rsLocked.filter((b) => b !== null).length +
      this.q32Locked.filter((b) => b !== null).length +
      this.msbLocked.filter((b) => b !== null).length +
      this.lsbLocked.filter((b) => b !== null).length;
    return {
      active: this.signature !== null && this.totalBlocks > 0,
      frames: this.frameCount,
      lockedBlocks: locked,
      totalBlocks: this.totalBlocks,
      snrGainDb: this.frameCount > 1 ? 10 * Math.log10(this.frameCount) : 0,
      msbLocked: this.msbCodeBits !== null,
    };
  }

  public processFrame(img: RawImage): DecodeResult {
    return decodeQ64Internal(img, this);
  }

  /** @internal */
  public _ensureSession(header: Q64Header, M: number, totalBlocks: number): void {
    const sig = `${header.gridSize}-${header.tier}-${header.ecc}-${header.payloadLen}-${header.metaA}`;
    if (this.signature === sig) return;
    this.reset();
    this.signature = sig;
    this.gridSize = header.gridSize;
    this.totalBlocks = totalBlocks;

    const scheme = getEccSchemeForTier(header.tier);
    if (scheme === 'MLC-LDPC') {
      const mlc = planQ64MlcBlocks(M, header.ecc);
      this.msbLocked = new Array(mlc.msbPlan.blockCount).fill(null);
      this.lsbLocked = new Array(mlc.lsbPlan.blockCount).fill(null);
      this.accMsbLlr = new Float32Array(M * 3);
      this.accLsbLlr = new Float32Array(M * 3);
    } else if (scheme === 'IRA-LDPC') {
      const p = planQ32LdpcBlocks(M, header.ecc);
      this.q32Locked = new Array(p.blockCount).fill(null);
      this.accQ32Llr = new Float32Array(M * 5);
    } else {
      const cap = getCapacityBreakdown(header.gridSize, header.tier, header.ecc);
      const rsPlan = planRsBlocks(cap.rawCapacityBytes, header.ecc);
      this.rsLocked = new Array(rsPlan.blockCount).fill(null);
    }

    const len = header.gridSize * header.gridSize;
    this.sumR = new Float64Array(len);
    this.sumG = new Float64Array(len);
    this.sumB = new Float64Array(len);
    this.frameCount = 0;
  }

  /** @internal */
  public _pullStateInto(state: UnifiedDecodeState): void {
    for (let i = 0; i < this.rsLocked.length; i++) if (this.rsLocked[i]) state.rsLocked[i] = this.rsLocked[i];
    for (let i = 0; i < this.q32Locked.length; i++) if (this.q32Locked[i]) state.q32Locked[i] = this.q32Locked[i];
    for (let i = 0; i < this.msbLocked.length; i++) if (this.msbLocked[i]) state.msbLocked[i] = this.msbLocked[i];
    for (let i = 0; i < this.lsbLocked.length; i++) if (this.lsbLocked[i]) state.lsbLocked[i] = this.lsbLocked[i];
    if (this.msbCodeBits) state.msbCodeBits = this.msbCodeBits;
  }

  /** @internal */
  public _saveStateFrom(state: UnifiedDecodeState): void {
    for (let i = 0; i < this.rsLocked.length; i++) if (state.rsLocked[i]) this.rsLocked[i] = state.rsLocked[i];
    for (let i = 0; i < this.q32Locked.length; i++) if (state.q32Locked[i]) this.q32Locked[i] = state.q32Locked[i];
    for (let i = 0; i < this.msbLocked.length; i++) if (state.msbLocked[i]) this.msbLocked[i] = state.msbLocked[i];
    for (let i = 0; i < this.lsbLocked.length; i++) if (state.lsbLocked[i]) this.lsbLocked[i] = state.lsbLocked[i];
    if (state.msbCodeBits) this.msbCodeBits = state.msbCodeBits;
  }

  /** @internal */
  public _accumulateGrid(
    gridR: Float64Array,
    gridG: Float64Array,
    gridB: Float64Array
  ): { avgR: Float64Array; avgG: Float64Array; avgB: Float64Array; count: number } {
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
    const inv = 1 / this.frameCount;
    const avgR = new Float64Array(len);
    const avgG = new Float64Array(len);
    const avgB = new Float64Array(len);
    for (let i = 0; i < len; i++) {
      avgR[i] = this.sumR![i] * inv;
      avgG[i] = this.sumG![i] * inv;
      avgB[i] = this.sumB![i] * inv;
    }
    return { avgR, avgG, avgB, count: this.frameCount };
  }

  /** @internal */
  public _getAccLlrs() {
    return {
      q32: this.accQ32Llr ?? undefined,
      msb: this.accMsbLlr ?? undefined,
      lsb: this.accLsbLlr ?? undefined,
    };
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
  const calField = buildCalibrationField(layout, sampler, true);

  const gridR = new Float64Array(N * N);
  const gridG = new Float64Array(N * N);
  const gridB = new Float64Array(N * N);
  const confidenceMap = new Float32Array(N * N);
  confidenceMap.fill(1.0);

  const M = layout.rawDataCount;
  const sampleStride = Math.max(1, Math.floor(M / 480));
  const constellationSamples: ConstellationSample[] = [];
  let confSum = 0;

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
  const eccScheme = capacity.eccScheme;
  const isFountain = header.mode === 'fountain-packet';
  const activeFusion = !isFountain ? fusion : undefined;

  const rsPlan = eccScheme === 'Soft-RS' ? planRsBlocks(capacity.rawCapacityBytes, header.ecc) : null;
  const q32Plan = eccScheme === 'IRA-LDPC' ? planQ32LdpcBlocks(M, header.ecc) : null;
  const mlcPlan = eccScheme === 'MLC-LDPC' ? planQ64MlcBlocks(M, header.ecc) : null;
  const totalBlocks = capacity.rsBlocks;

  const state: UnifiedDecodeState = {
    rsLocked: rsPlan ? new Array(rsPlan.blockCount).fill(null) : [],
    q32Locked: q32Plan ? new Array(q32Plan.blockCount).fill(null) : [],
    msbLocked: mlcPlan ? new Array(mlcPlan.msbPlan.blockCount).fill(null) : [],
    lsbLocked: mlcPlan ? new Array(mlcPlan.lsbPlan.blockCount).fill(null) : [],
    msbCodeBits: null,
    totalErrors: 0,
    totalErasures: 0,
    ldpcIterations: 0,
    softErasureTriggered: false,
    adaptiveEqualizerUsed: false,
    deconvolutionUsed: false,
    updatedConfidences: null,
  };

  if (activeFusion) {
    activeFusion._ensureSession(header, M, totalBlocks);
    activeFusion._pullStateInto(state);
  }

  const accLlrs = activeFusion?._getAccLlrs();
  let remaining = totalBlocks;
  let msbPlaneLocked: boolean | undefined;
  let temporalFramesFused = 1;

  const executeOnGrid = (gR: Float64Array, gG: Float64Array, gB: Float64Array, useAcc: boolean) => {
    if (eccScheme === 'MLC-LDPC') {
      const r = runQ64MlcMultiPass(
        gR,
        gG,
        gB,
        header,
        state,
        useAcc ? accLlrs?.msb : undefined,
        useAcc ? accLlrs?.lsb : undefined
      );
      msbPlaneLocked = r.msbDone;
      return r.remainingTotal;
    } else if (eccScheme === 'IRA-LDPC' && q32Plan) {
      const r = runQ32LdpcMultiPass(gR, gG, gB, header, q32Plan, state, useAcc ? accLlrs?.q32 : undefined);
      return r.remaining;
    } else if (rsPlan) {
      return runRsMultiPass(gR, gG, gB, header, rsPlan, state);
    }
    return totalBlocks;
  };

  // Try decoding on fresh frame (including MRC LLR accumulation if fusion active)
  remaining = executeOnGrid(gridR, gridG, gridB, true);

  if (activeFusion) {
    activeFusion._saveStateFrom(state);
    const acc = activeFusion._accumulateGrid(gridR, gridG, gridB);
    temporalFramesFused = acc.count;
    // If still incomplete and we have >= 2 frames, also try the coherent averaged RGB super-grid!
    if (remaining > 0 && acc.count >= 2) {
      remaining = executeOnGrid(acc.avgR, acc.avgG, acc.avgB, false);
      activeFusion._saveStateFrom(state);
    }
  }

  // Update confidenceMap & avgConfidence from winning equalized / MLC pass for accurate HUD display!
  let avgConf = confSum / Math.max(1, M);
  if (state.updatedConfidences) {
    let s = 0;
    for (let i = 0; i < M; i++) {
      const c = state.updatedConfidences[i];
      confidenceMap[layout.interleavedDataIndices[i]] = c;
      s += c;
    }
    avgConf = s / Math.max(1, M);
  }

  const decodeMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  const recoveredBlocks = totalBlocks - remaining;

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
    avgConfidence: avgConf,
    eccScheme,
    rsBlocksTotal: totalBlocks,
    rsBlocksRecovered: recoveredBlocks,
    rsErrorsCorrected: state.totalErrors,
    rsErasuresCorrected: state.totalErasures,
    ldpcIterations: state.ldpcIterations,
    msbPlaneLocked,
    softErasureTriggered: state.softErasureTriggered,
    adaptiveEqualizerUsed: state.adaptiveEqualizerUsed,
    deconvolutionUsed: state.deconvolutionUsed,
    temporalFramesFused,
    crcValid: false,
  };

  if (remaining > 0) {
    const mlcHint =
      eccScheme === 'MLC-LDPC'
        ? msbPlaneLocked
          ? ' [1단계 MSB 잠금✓ · 2단계 LSB LDPC LLR 누적 중]'
          : ' [1단계 MSB 스캔 중]'
        : '';
    return {
      ok: false,
      error:
        temporalFramesFused > 1
          ? `광학 누적 스캔 중 (${recoveredBlocks}/${totalBlocks} 블록 · ${temporalFramesFused}프레임)${mlcHint}`
          : `${eccScheme} 오류정정 한계 초과 (${remaining}/${totalBlocks} 블록 미복구)${mlcHint}. 카메라를 1초 고정하거나 라이트박스 확대·높은 ECC를 사용해보세요.`,
      header,
      telemetry: baseTelemetry,
    };
  }

  // Assemble exact recovered net byte buffer
  let recoveredNet: Uint8Array;
  if (eccScheme === 'MLC-LDPC') {
    const msbBytes = assembleLockedBytes(state.msbLocked);
    const lsbBytes = assembleLockedBytes(state.lsbLocked);
    recoveredNet = new Uint8Array(msbBytes.length + lsbBytes.length);
    recoveredNet.set(msbBytes, 0);
    recoveredNet.set(lsbBytes, msbBytes.length);
  } else if (eccScheme === 'IRA-LDPC') {
    recoveredNet = assembleLockedBytes(state.q32Locked);
  } else {
    recoveredNet = assembleLockedBytes(state.rsLocked);
  }

  const finalized = finalizeDecodedPayload(header, recoveredNet, baseTelemetry);
  if (!finalized.ok && activeFusion) {
    activeFusion.clearLockedBlocks();
  }
  return finalized;
}

export function decodeQ64ImageData(img: RawImage): DecodeResult {
  return decodeQ64Internal(img);
}
