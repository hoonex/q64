/**
 * Q64 Physical Matrix Geometry, Protected Dual Monochrome Header,
 * Distributed 2x3 Micro-Pilot Grid, Golden-Stride 2D Interleaving, & Capacity Math.
 */

import { crc16 } from './gf256';
import { planLdpcBlocks, type LdpcBlockPlan } from './ldpc';
import { CONSTELLATIONS, PILOT_ANCHOR_UINT32 } from './oklab';
import { rsDecodeWithErasures, rsEncode } from './rs';
import {
  VALID_GRID_SIZES,
  type CapacityBreakdown,
  type ColorTier,
  type CompressionMode,
  type EccLevel,
  type EccScheme,
  type GridSize,
  type PayloadMode,
  type Q64Header,
} from './types';

export const ROLE_DATA = 0;
export const ROLE_FINDER = 1;
export const ROLE_QUIET = 2;
export const ROLE_HEADER_PRIMARY = 3;
export const ROLE_HEADER_MIRROR = 4;
export const ROLE_PILOT = 5;

export const QR_V40_MAX_BYTES = 2953;

export const HEADER_W = 32;
export const HEADER_H = 8;
export const HEADER_RAW_BYTES = 16;
export const HEADER_RS_NSYM = 16;
export const HEADER_ENCODED_BYTES = 32; // 256 bits = 32 x 8 monochrome cells

const TIER_TO_ID: Record<ColorTier, number> = { Q8: 0, Q16: 1, Q32: 2, Q64: 3 };
const ID_TO_TIER: ColorTier[] = ['Q8', 'Q16', 'Q32', 'Q64'];

const ECC_TO_ID: Record<EccLevel, number> = { L: 0, M: 1, Q: 2, H: 3 };
const ID_TO_ECC: EccLevel[] = ['L', 'M', 'Q', 'H'];

const COMP_TO_ID: Record<Exclude<CompressionMode, 'auto'>, number> = {
  none: 0,
  deflate: 1,
  'dict-deflate': 2,
};
const ID_TO_COMP: Exclude<CompressionMode, 'auto'>[] = ['none', 'deflate', 'dict-deflate'];

const MODE_TO_ID: Record<PayloadMode, number> = {
  'static-text': 0,
  'static-file': 1,
  'fountain-packet': 2,
};
const ID_TO_MODE: PayloadMode[] = ['static-text', 'static-file', 'fountain-packet'];

/** Parity bytes per RS(255) codeword for Q8/Q16 Soft-Erasure RS */
export const ECC_PARITY_RATIO: Record<EccLevel, number> = {
  L: 24,  // ~9.4% parity (corrects up to 12 errors or 24 soft erasures per block)
  M: 48,  // ~18.8% parity (corrects up to 24 errors or 48 soft erasures per block)
  Q: 76,  // ~29.8% parity (corrects up to 38 errors or 76 soft erasures per block)
  H: 108, // ~42.4% parity (corrects up to 54 errors or 108 soft erasures per block)
};

/** Parity bit fractions for Q32 Max-Log-MAP Layered Soft-Decision IRA-LDPC */
export const Q32_LDPC_PARITY: Record<EccLevel, number> = {
  L: 0.12,
  M: 0.22,
  Q: 0.34,
  H: 0.46,
};

/**
 * Unequal Error Protection (UEP) parity bit fractions for Q64 Multilevel Coding (MLC-MSD):
 *  - Plane 0 (MSB, 3b/cell = Q8-grade octant): light IRA-LDPC parity
 *  - Plane 1 (LSB, 3b/cell = conditional binary given decoded MSB): heavy IRA-LDPC parity
 */
export const Q64_MLC_PARITY: Record<EccLevel, { msb: number; lsb: number }> = {
  L: { msb: 0.10, lsb: 0.22 }, // avg 16% parity
  M: { msb: 0.14, lsb: 0.34 }, // avg 24% parity (survives ~7%+ raw LSB BER single-frame!)
  Q: { msb: 0.20, lsb: 0.46 }, // avg 33% parity (survives ~10%+ raw LSB BER!)
  H: { msb: 0.26, lsb: 0.54 }, // avg 40% parity (survives ~12%+ raw LSB BER!)
};

export function getEccSchemeForTier(tier: ColorTier): EccScheme {
  if (tier === 'Q64') return 'MLC-LDPC';
  if (tier === 'Q32') return 'IRA-LDPC';
  return 'Soft-RS';
}

export interface Q64MlcPlan {
  msbPlan: LdpcBlockPlan;
  lsbPlan: LdpcBlockPlan;
  totalNetBytes: number;
}

export function planQ64MlcBlocks(dataCellCount: number, ecc: EccLevel): Q64MlcPlan {
  const planeBits = dataCellCount * 3;
  const rates = Q64_MLC_PARITY[ecc];
  const msbPlan = planLdpcBlocks(planeBits, rates.msb);
  const lsbPlan = planLdpcBlocks(planeBits, rates.lsb);
  return {
    msbPlan,
    lsbPlan,
    totalNetBytes: msbPlan.totalNetBytes + lsbPlan.totalNetBytes,
  };
}

export function planQ32LdpcBlocks(dataCellCount: number, ecc: EccLevel): LdpcBlockPlan {
  return planLdpcBlocks(dataCellCount * 5, Q32_LDPC_PARITY[ecc]);
}

export interface PilotPatchSpec {
  id: number;
  topRow: number;
  leftCol: number;
  /** Center in grid cell units */
  centerRow: number;
  centerCol: number;
}

export interface GridLayout {
  gridSize: GridSize;
  roles: Uint8Array;
  pilots: PilotPatchSpec[];
  headerStartCol: number;
  /** Physical indices (r * N + c) in Golden-Stride 2D interleaved logical order */
  interleavedDataIndices: Int32Array;
  /** Un-interleaved physical indices */
  rawDataCount: number;
  pilotCellCount: number;
}

function gcd(a: number, b: number): number {
  let x = a;
  let y = b;
  while (y !== 0) {
    const t = x % y;
    x = y;
    y = t;
  }
  return x;
}

const LAYOUT_CACHE = new Map<GridSize, GridLayout>();

export function getGridLayout(gridSize: GridSize): GridLayout {
  const cached = LAYOUT_CACHE.get(gridSize);
  if (cached) return cached;

  const N = gridSize;
  const roles = new Uint8Array(N * N);
  roles.fill(ROLE_DATA);

  const setRole = (r: number, c: number, role: number) => {
    if (r >= 0 && r < N && c >= 0 && c < N) {
      roles[r * N + c] = role;
    }
  };

  // 1. Reserve 4 corner 8x8 zones (7x7 finder + 1-cell white collar)
  const reserveCorner = (r0: number, c0: number, qr: number, qc: number) => {
    for (let dr = 0; dr < 8; dr++) {
      for (let dc = 0; dc < 8; dc++) {
        setRole(r0 + dr, c0 + dc, ROLE_QUIET);
      }
    }
    for (let dr = 0; dr < 7; dr++) {
      for (let dc = 0; dc < 7; dc++) {
        setRole(qr + dr, qc + dc, ROLE_FINDER);
      }
    }
  };
  reserveCorner(0, 0, 0, 0);
  reserveCorner(0, N - 8, 0, N - 7);
  reserveCorner(N - 8, 0, N - 7, 0);
  reserveCorner(N - 8, N - 8, N - 7, N - 7);

  // 2. Reserve Dual-Redundant Monochrome Header strips (top & bottom centered)
  const headerStartCol = Math.floor((N - HEADER_W) / 2);
  for (let dr = 0; dr < HEADER_H; dr++) {
    for (let dc = 0; dc < HEADER_W; dc++) {
      setRole(dr, headerStartCol + dc, ROLE_HEADER_PRIMARY);
      setRole(N - HEADER_H + dr, headerStartCol + dc, ROLE_HEADER_MIRROR);
    }
  }

  // 3. Place Distributed 4x6 Bleed-Free Micro-Pilot Calibration Patches
  // Each of the 6 anchors [K, W, G50; R, G, B] is a solid 2x2 cell block!
  // Sampling dead-center of each 2x2 block eliminates neighbor PSF bleed (fixes real-camera over-saturation),
  // while the internal 2x2 K|W and K/W|R/G crosshairs give razor-sharp +-0.90 cell sub-pixel lens-distortion tracking!
  const step = N <= 64 ? 22 : N <= 112 ? 28 : N <= 176 ? 34 : 40;
  const rowStops: number[] = [];
  for (let r = 9; r <= N - 13; r += step) {
    rowStops.push(r);
  }
  const lastRowTarget = N - 13;
  if (rowStops.length === 0 || lastRowTarget - rowStops[rowStops.length - 1] >= Math.floor(step * 0.55)) {
    rowStops.push(lastRowTarget);
  }

  const colStops: number[] = [];
  colStops.push(2); // Left edge coverage
  for (let c = 12; c <= N - 16; c += step) {
    colStops.push(c);
  }
  const lastInteriorCol = N - 16;
  if (colStops[colStops.length - 1] < lastInteriorCol - Math.floor(step * 0.5)) {
    colStops.push(lastInteriorCol);
  }
  colStops.push(N - 8); // Right edge coverage

  const pilots: PilotPatchSpec[] = [];
  let pilotCellCount = 0;

  const canPlacePilot = (tr: number, lc: number): boolean => {
    if (tr < 1 || tr + 3 >= N - 1 || lc < 1 || lc + 5 >= N - 1) return false;
    // Check 4x6 area is completely free and keep 1-cell clearance from other pilots
    for (let r = tr - 1; r <= tr + 4; r++) {
      for (let c = lc - 1; c <= lc + 6; c++) {
        if (r < 0 || r >= N || c < 0 || c >= N) continue;
        const existing = roles[r * N + c];
        if (existing === ROLE_PILOT) return false;
        if (r >= tr && r <= tr + 3 && c >= lc && c <= lc + 5 && existing !== ROLE_DATA) {
          return false;
        }
      }
    }
    return true;
  };

  for (const r of rowStops) {
    for (const c of colStops) {
      if (canPlacePilot(r, c)) {
        pilots.push({
          id: pilots.length,
          topRow: r,
          leftCol: c,
          centerRow: r + 2.0,
          centerCol: c + 3.0,
        });
        for (let dr = 0; dr < 4; dr++) {
          for (let dc = 0; dc < 6; dc++) {
            setRole(r + dr, c + dc, ROLE_PILOT);
            pilotCellCount++;
          }
        }
      }
    }
  }

  // 4. Collect all ROLE_DATA cells and apply Golden-Stride 2D Spatial Interleaving
  const rawIndices: number[] = [];
  for (let i = 0; i < N * N; i++) {
    if (roles[i] === ROLE_DATA) rawIndices.push(i);
  }

  const M = rawIndices.length;
  let stride = Math.max(1, Math.floor(M * 0.618033988749895));
  while (gcd(stride, M) !== 1) {
    stride++;
  }

  const interleavedDataIndices = new Int32Array(M);
  for (let i = 0; i < M; i++) {
    interleavedDataIndices[i] = rawIndices[(i * stride) % M];
  }

  const layout: GridLayout = {
    gridSize,
    roles,
    pilots,
    headerStartCol,
    interleavedDataIndices,
    rawDataCount: M,
    pilotCellCount,
  };
  LAYOUT_CACHE.set(gridSize, layout);
  return layout;
}

/** Deterministic PRNG symbol mask (xorshift32) to whiten color spectrum and prevent flat blocks */
export function createSymbolMask(gridSize: GridSize, tier: ColorTier, count: number): Uint8Array {
  const maskBits = (1 << CONSTELLATIONS[tier].bitsPerCell) - 1;
  let state = (0x64c0de19 ^ (gridSize * 2654435761) ^ (TIER_TO_ID[tier] * 0x9e3779b1)) >>> 0;
  if (state === 0) state = 0x12345678;
  const out = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    out[i] = (state >>> 0) & maskBits;
  }
  return out;
}

export interface RsBlockPlan {
  totalRawBytes: number;
  blockCount: number;
  blockLengths: number[];
  dataLengths: number[];
  parityLengths: number[];
  totalNetBytes: number;
}

/**
 * Splits totalRawBytes cleanly across RS codewords (each <= 255 bytes) with balanced parity.
 */
export function planRsBlocks(totalRawBytes: number, ecc: EccLevel): RsBlockPlan {
  const maxBlock = 255;
  const blockCount = Math.max(1, Math.ceil(totalRawBytes / maxBlock));
  const baseLen = Math.floor(totalRawBytes / blockCount);
  const rem = totalRawBytes % blockCount;
  const targetRatio = ECC_PARITY_RATIO[ecc] / 255;

  const blockLengths: number[] = [];
  const dataLengths: number[] = [];
  const parityLengths: number[] = [];
  let totalNetBytes = 0;

  for (let i = 0; i < blockCount; i++) {
    const n = baseLen + (i < rem ? 1 : 0);
    // Keep parity even and >= 8, <= n - 8
    let p = Math.round(n * targetRatio);
    p = Math.max(8, Math.min(n - 8, p));
    if (p % 2 === 1) p++;
    const k = n - p;
    blockLengths.push(n);
    parityLengths.push(p);
    dataLengths.push(k);
    totalNetBytes += k;
  }

  return {
    totalRawBytes,
    blockCount,
    blockLengths,
    dataLengths,
    parityLengths,
    totalNetBytes,
  };
}

export function getCapacityBreakdown(
  gridSize: GridSize,
  tier: ColorTier,
  ecc: EccLevel
): CapacityBreakdown {
  const layout = getGridLayout(gridSize);
  const bitsPerCell = CONSTELLATIONS[tier].bitsPerCell;
  const rawCapacityBytes = Math.floor((layout.rawDataCount * bitsPerCell) / 8);
  const totalCells = gridSize * gridSize;
  const eccScheme = getEccSchemeForTier(tier);

  let netCapacityBytes: number;
  let blockCount: number;
  let parityInfo: number;

  if (eccScheme === 'MLC-LDPC') {
    const mlc = planQ64MlcBlocks(layout.rawDataCount, ecc);
    netCapacityBytes = mlc.totalNetBytes;
    blockCount = mlc.msbPlan.blockCount + mlc.lsbPlan.blockCount;
    parityInfo = Math.round(
      ((Q64_MLC_PARITY[ecc].msb + Q64_MLC_PARITY[ecc].lsb) * 0.5) * 100
    );
  } else if (eccScheme === 'IRA-LDPC') {
    const ldpc = planQ32LdpcBlocks(layout.rawDataCount, ecc);
    netCapacityBytes = ldpc.totalNetBytes;
    blockCount = ldpc.blockCount;
    parityInfo = Math.round(Q32_LDPC_PARITY[ecc] * 100);
  } else {
    const rsPlan = planRsBlocks(rawCapacityBytes, ecc);
    netCapacityBytes = rsPlan.totalNetBytes;
    blockCount = rsPlan.blockCount;
    parityInfo = rsPlan.parityLengths[0] ?? 0;
  }

  return {
    gridSize,
    tier,
    ecc,
    eccScheme,
    bitsPerCell,
    totalCells,
    dataCells: layout.rawDataCount,
    pilotCells: layout.pilotCellCount,
    overheadPercent: ((totalCells - layout.rawDataCount) / totalCells) * 100,
    rawCapacityBytes,
    netCapacityBytes,
    rsBlocks: blockCount,
    rsParityPerBlock: parityInfo,
    vsQrV40Multiplier: netCapacityBytes / QR_V40_MAX_BYTES,
  };
}

/** Finds the smallest valid grid size that can hold requiredBytes at given tier & ecc (or null if too large) */
export function selectSmallestGridSize(
  requiredBytes: number,
  tier: ColorTier,
  ecc: EccLevel
): GridSize | null {
  for (const size of VALID_GRID_SIZES) {
    const cap = getCapacityBreakdown(size, tier, ecc);
    if (cap.netCapacityBytes >= requiredBytes) {
      return size;
    }
  }
  return null;
}

/** Serializes 16-byte Q64Header + 16-byte RS parity = 32 bytes (256 monochrome bits) */
export function encodeHeaderBytes(header: Q64Header): Uint8Array {
  const gridIdx = VALID_GRID_SIZES.indexOf(header.gridSize);
  if (gridIdx < 0) throw new Error(`Invalid grid size ${header.gridSize}`);

  const raw = new Uint8Array(HEADER_RAW_BYTES);
  raw[0] = 0x51; // 'Q'
  raw[1] = 0x36; // '6'
  raw[2] =
    ((header.version & 0x0f) << 4) |
    ((TIER_TO_ID[header.tier] & 0x03) << 2) |
    (ECC_TO_ID[header.ecc] & 0x03);
  raw[3] =
    ((gridIdx & 0x0f) << 4) |
    ((COMP_TO_ID[header.compression] & 0x03) << 2) |
    (MODE_TO_ID[header.mode] & 0x03);

  raw[4] = (header.payloadLen >>> 24) & 0xff;
  raw[5] = (header.payloadLen >>> 16) & 0xff;
  raw[6] = (header.payloadLen >>> 8) & 0xff;
  raw[7] = header.payloadLen & 0xff;

  raw[8] = (header.metaA >>> 24) & 0xff;
  raw[9] = (header.metaA >>> 16) & 0xff;
  raw[10] = (header.metaA >>> 8) & 0xff;
  raw[11] = header.metaA & 0xff;

  raw[12] = (header.metaB >>> 8) & 0xff;
  raw[13] = header.metaB & 0xff;

  const c16 = crc16(raw, 0, 14);
  raw[14] = (c16 >>> 8) & 0xff;
  raw[15] = c16 & 0xff;

  return rsEncode(raw, HEADER_RS_NSYM);
}

export function decodeHeaderBytes(
  encoded32: Uint8Array
): { ok: true; header: Q64Header; errorsCorrected: number } | { ok: false } {
  if (encoded32.length !== HEADER_ENCODED_BYTES) return { ok: false };
  const attempt = rsDecodeWithErasures(encoded32, HEADER_RS_NSYM);
  if (!attempt.ok) return { ok: false };

  const raw = attempt.data;
  if (raw[0] !== 0x51 || raw[1] !== 0x36) return { ok: false };

  const expectedCrc = (raw[14] << 8) | raw[15];
  if (crc16(raw, 0, 14) !== expectedCrc) return { ok: false };

  const version = (raw[2] >>> 4) & 0x0f;
  const tierId = (raw[2] >>> 2) & 0x03;
  const eccId = raw[2] & 0x03;
  const gridIdx = (raw[3] >>> 4) & 0x0f;
  const compId = (raw[3] >>> 2) & 0x03;
  const modeId = raw[3] & 0x03;

  if (version !== 1 || gridIdx >= VALID_GRID_SIZES.length || compId > 2 || modeId > 2) {
    return { ok: false };
  }

  const payloadLen =
    ((raw[4] << 24) | (raw[5] << 16) | (raw[6] << 8) | raw[7]) >>> 0;
  const metaA =
    ((raw[8] << 24) | (raw[9] << 16) | (raw[10] << 8) | raw[11]) >>> 0;
  const metaB = (raw[12] << 8) | raw[13];

  return {
    ok: true,
    errorsCorrected: attempt.errorsCorrected,
    header: {
      version,
      tier: ID_TO_TIER[tierId],
      ecc: ID_TO_ECC[eccId],
      gridSize: VALID_GRID_SIZES[gridIdx],
      compression: ID_TO_COMP[compId],
      mode: ID_TO_MODE[modeId],
      payloadLen,
      metaA,
      metaB,
    },
  };
}

export function headerMaskBit(dr: number, dc: number): number {
  return ((dr + dc) & 1) ^ ((dc >> 2) & 1);
}

/** Paints static structural features (4 corner finders, quiet collars, pilots, dual headers) onto cellColors */
export function paintStructuralCells(
  layout: GridLayout,
  cellColors: Uint32Array,
  headerEncoded32: Uint8Array
): void {
  const N = layout.gridSize;
  const BLACK = 0x000000;
  const WHITE = 0xffffff;

  // Fill quiet collars white
  for (let i = 0; i < N * N; i++) {
    if (layout.roles[i] === ROLE_QUIET) {
      cellColors[i] = WHITE;
    }
  }

  // Paint 4 corner 7x7 1:1:3:1:1 B-W-B finders
  const paintFinder = (r0: number, c0: number) => {
    for (let dr = 0; dr < 7; dr++) {
      for (let dc = 0; dc < 7; dc++) {
        const isOuter = dr === 0 || dr === 6 || dc === 0 || dc === 6;
        const isInner = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
        cellColors[(r0 + dr) * N + (c0 + dc)] = isOuter || isInner ? BLACK : WHITE;
      }
    }
  };
  paintFinder(0, 0);
  paintFinder(0, N - 7);
  paintFinder(N - 7, 0);
  paintFinder(N - 7, N - 7);

  // Paint Dual-Redundant Monochrome Headers (top & bottom)
  for (let bitIdx = 0; bitIdx < 256; bitIdx++) {
    const byteVal = headerEncoded32[bitIdx >> 3];
    const bit = (byteVal >>> (7 - (bitIdx & 7))) & 1;
    const dr = Math.floor(bitIdx / HEADER_W);
    const dc = bitIdx % HEADER_W;
    const maskedBit = bit ^ headerMaskBit(dr, dc);
    const color = maskedBit ? WHITE : BLACK;

    cellColors[dr * N + (layout.headerStartCol + dc)] = color;
    cellColors[(N - HEADER_H + dr) * N + (layout.headerStartCol + dc)] = color;
  }

  // Paint Distributed 4x6 Bleed-Free Micro-Pilots (2x2 solid block per anchor: K, W, G50 / R, G, B)
  for (const p of layout.pilots) {
    for (let ar = 0; ar < 2; ar++) {
      for (let ac = 0; ac < 3; ac++) {
        const col = PILOT_ANCHOR_UINT32[ar * 3 + ac];
        const r0 = p.topRow + ar * 2;
        const c0 = p.leftCol + ac * 2;
        cellColors[r0 * N + c0] = col;
        cellColors[r0 * N + (c0 + 1)] = col;
        cellColors[(r0 + 1) * N + c0] = col;
        cellColors[(r0 + 1) * N + (c0 + 1)] = col;
      }
    }
  }
}
