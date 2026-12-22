/**
 * Q64 High-Capacity Optical Matrix Encoder & Multi-Target Renderer (ImageData / Canvas / SVG).
 *
 * Hybrid Optimal Channel-Coding Architecture:
 *  - Q8 / Q16:  Soft-Erasure Reed-Solomon (GF(256)) + Golden-Stride 2D Interleaving
 *  - Q32:       DVB-S2 Systematic Layered Soft-Decision IRA-LDPC (Max-Log-MAP per-bit LLR!)
 *  - Q64:       Imai–Hirakawa Multilevel Coding + Multistage Decoding (MLC-MSD) Dual IRA-LDPC
 *               (Plane 0 MSB = Q8-grade octant with light LDPC, Plane 1 LSB = conditional binary with heavy LDPC!)
 */

import { compressPayload, packFileEnvelope, utf8Encode } from './compression';
import type { FountainEncoder } from './fountain';
import { crc32 } from './gf256';
import {
  createSymbolMask,
  encodeHeaderBytes,
  getCapacityBreakdown,
  getEccSchemeForTier,
  getGridLayout,
  paintStructuralCells,
  planQ32LdpcBlocks,
  planQ64MlcBlocks,
  planRsBlocks,
  selectSmallestGridSize,
} from './layout';
import { bytesToBits, getIraLdpcCode, ldpcEncodeBits, type LdpcBlockPlan } from './ldpc';
import { CONSTELLATIONS, LEVELS_4_OPTICAL, rgbToUint32, uint32ToRgb } from './oklab';
import { rsEncode } from './rs';
import type {
  ColorTier,
  CompressionMode,
  EccLevel,
  EncodeOptions,
  GridSize,
  PayloadMode,
  Q64EncodedFrame,
  Q64Header,
} from './types';

export interface RawImage {
  data: Uint8ClampedArray;
  width: number;
  height: number;
}

/**
 * Unpacks byte stream into symbols of `bitsPerCell` bits (MSB-first).
 */
export function bytesToSymbols(bytes: Uint8Array, bitsPerCell: number, symbolCount: number): Uint8Array {
  const symbols = new Uint8Array(symbolCount);
  let bitPos = 0;
  const totalBits = bytes.length * 8;

  for (let s = 0; s < symbolCount; s++) {
    let val = 0;
    for (let b = 0; b < bitsPerCell; b++) {
      val <<= 1;
      if (bitPos < totalBits) {
        const byteIdx = bitPos >> 3;
        const bitOffset = 7 - (bitPos & 7);
        val |= (bytes[byteIdx] >>> bitOffset) & 1;
      }
      bitPos++;
    }
    symbols[s] = val;
  }
  return symbols;
}

/** Encodes a byte buffer across balanced IRA-LDPC codeblocks and round-robin bit-interleaves them */
export function encodeLdpcBitStream(dataBytes: Uint8Array, plan: LdpcBlockPlan): Uint8Array {
  const blockCodewords: Uint8Array[] = [];
  let byteOffset = 0;

  for (let b = 0; b < plan.blockCount; b++) {
    const kBits = plan.infoBitsPerBlock[b];
    const mBits = plan.parityBitsPerBlock[b];
    const kBytes = kBits / 8;
    const slice = dataBytes.subarray(byteOffset, byteOffset + kBytes);
    byteOffset += kBytes;

    const code = getIraLdpcCode(kBits, mBits);
    const infoBits = bytesToBits(slice, kBits);
    blockCodewords.push(ldpcEncodeBits(code, infoBits));
  }

  // Round-robin bit interleaving across LDPC codeblocks
  const out = new Uint8Array(plan.totalRawBits);
  const maxLen = Math.max(...plan.blockLengths);
  let w = 0;
  for (let pos = 0; pos < maxLen; pos++) {
    for (let b = 0; b < plan.blockCount; b++) {
      if (pos < blockCodewords[b].length) {
        out[w++] = blockCodewords[b][pos];
      }
    }
  }
  return out;
}

/**
 * Core frame assembly using tier-optimal channel coding (Soft-RS for Q8/Q16, IRA-LDPC for Q32, MLC-LDPC for Q64).
 */
function buildFrameFromPayload(params: {
  encodedPayload: Uint8Array;
  rawInputBytes: number;
  usedCompression: Exclude<CompressionMode, 'auto'>;
  compressionRatio: number;
  mode: PayloadMode;
  metaA: number;
  metaB: number;
  payloadLenField: number;
  tier: ColorTier;
  ecc: EccLevel;
  gridSize: GridSize;
  fountain?: Q64EncodedFrame['fountain'];
}): Q64EncodedFrame {
  const {
    encodedPayload,
    rawInputBytes,
    usedCompression,
    compressionRatio,
    mode,
    metaA,
    metaB,
    payloadLenField,
    tier,
    ecc,
    gridSize,
    fountain,
  } = params;

  const layout = getGridLayout(gridSize);
  const cons = CONSTELLATIONS[tier];
  const capacity = getCapacityBreakdown(gridSize, tier, ecc);
  const eccScheme = getEccSchemeForTier(tier);

  if (encodedPayload.length > capacity.netCapacityBytes) {
    throw new Error(
      `Payload (${encodedPayload.length} B) exceeds Q64 ${tier}-${gridSize}-${ecc} net capacity (${capacity.netCapacityBytes} B)`
    );
  }

  // Pad payload cleanly to exact net capacity with deterministic whitening noise
  const paddedData = new Uint8Array(capacity.netCapacityBytes);
  paddedData.set(encodedPayload, 0);
  let padState = (0x513640a9 ^ encodedPayload.length ^ metaA) >>> 0 || 1;
  for (let i = encodedPayload.length; i < paddedData.length; i++) {
    padState ^= padState << 13;
    padState ^= padState >>> 17;
    padState ^= padState << 5;
    paddedData[i] = padState & 0xff;
  }

  const M = layout.rawDataCount;
  const mask = createSymbolMask(gridSize, tier, M);
  const cellColors = new Uint32Array(gridSize * gridSize);

  if (eccScheme === 'MLC-LDPC') {
    // Q64 Imai-Hirakawa Multilevel Coding (MLC-MSD):
    // Plane 0 (MSB, 3 bits/cell = Q8 octant) + Plane 1 (LSB, 3 bits/cell = fine conditional binary)
    const mlcPlan = planQ64MlcBlocks(M, ecc);
    const msbBytes = paddedData.subarray(0, mlcPlan.msbPlan.totalNetBytes);
    const lsbBytes = paddedData.subarray(
      mlcPlan.msbPlan.totalNetBytes,
      mlcPlan.msbPlan.totalNetBytes + mlcPlan.lsbPlan.totalNetBytes
    );

    const msbCodeBits = encodeLdpcBitStream(msbBytes, mlcPlan.msbPlan);
    const lsbCodeBits = encodeLdpcBitStream(lsbBytes, mlcPlan.lsbPlan);

    for (let i = 0; i < M; i++) {
      const m = mask[i];
      const rM = msbCodeBits[i * 3 + 0] ^ ((m >>> 5) & 1);
      const gM = msbCodeBits[i * 3 + 1] ^ ((m >>> 4) & 1);
      const bM = msbCodeBits[i * 3 + 2] ^ ((m >>> 3) & 1);
      const rL = lsbCodeBits[i * 3 + 0] ^ ((m >>> 2) & 1);
      const gL = lsbCodeBits[i * 3 + 1] ^ ((m >>> 1) & 1);
      const bL = lsbCodeBits[i * 3 + 2] ^ (m & 1);

      const physIdx = layout.interleavedDataIndices[i];
      cellColors[physIdx] = rgbToUint32({
        r: LEVELS_4_OPTICAL[(rM << 1) | rL],
        g: LEVELS_4_OPTICAL[(gM << 1) | gL],
        b: LEVELS_4_OPTICAL[(bM << 1) | bL],
      });
    }
  } else if (eccScheme === 'IRA-LDPC') {
    // Q32 Soft-Decision Layered IRA-LDPC (5 bits/cell)
    const ldpcPlan = planQ32LdpcBlocks(M, ecc);
    const codeBits = encodeLdpcBitStream(paddedData, ldpcPlan);
    for (let i = 0; i < M; i++) {
      const sym =
        (codeBits[i * 5 + 0] << 4) |
        (codeBits[i * 5 + 1] << 3) |
        (codeBits[i * 5 + 2] << 2) |
        (codeBits[i * 5 + 3] << 1) |
        codeBits[i * 5 + 4];
      const maskedSym = sym ^ mask[i];
      const physIdx = layout.interleavedDataIndices[i];
      cellColors[physIdx] = cons.rgbUint32[maskedSym];
    }
  } else {
    // Q8 / Q16 Soft-Erasure Reed-Solomon (GF(256))
    const rsPlan = planRsBlocks(capacity.rawCapacityBytes, ecc);
    const blocks: Uint8Array[] = [];
    let offset = 0;
    for (let b = 0; b < rsPlan.blockCount; b++) {
      const k = rsPlan.dataLengths[b];
      const p = rsPlan.parityLengths[b];
      const slice = paddedData.subarray(offset, offset + k);
      blocks.push(rsEncode(slice, p));
      offset += k;
    }

    const interleavedBytes = new Uint8Array(rsPlan.totalRawBytes);
    const maxBlockLen = Math.max(...rsPlan.blockLengths);
    let writeIdx = 0;
    for (let pos = 0; pos < maxBlockLen; pos++) {
      for (let b = 0; b < rsPlan.blockCount; b++) {
        if (pos < blocks[b].length) {
          interleavedBytes[writeIdx++] = blocks[b][pos];
        }
      }
    }

    const rawSymbols = bytesToSymbols(interleavedBytes, cons.bitsPerCell, M);
    for (let i = 0; i < M; i++) {
      const maskedSym = rawSymbols[i] ^ mask[i];
      const physIdx = layout.interleavedDataIndices[i];
      cellColors[physIdx] = cons.rgbUint32[maskedSym];
    }
  }

  const header: Q64Header = {
    version: 1,
    tier,
    ecc,
    gridSize,
    compression: usedCompression,
    mode,
    payloadLen: payloadLenField,
    metaA,
    metaB,
  };

  const headerEncoded32 = encodeHeaderBytes(header);
  paintStructuralCells(layout, cellColors, headerEncoded32);

  return {
    gridSize,
    header,
    cellColors,
    cellRoles: layout.roles,
    capacity,
    rawInputBytes,
    compressedBytes: encodedPayload.length,
    compressionRatio,
    usedCompression,
    fountain,
  };
}

/**
 * Encodes UTF-8 text into a single static Q64 optical matrix frame.
 */
export function encodeStaticText(text: string, options: EncodeOptions = {}): Q64EncodedFrame {
  const tier: ColorTier = options.tier ?? 'Q16';
  const ecc: EccLevel = options.ecc ?? 'M';
  const compression: CompressionMode = options.compression ?? 'auto';

  const rawBytes = utf8Encode(text);
  const rawCrc = crc32(rawBytes);
  const comp = compressPayload(rawBytes, compression);

  const gridSize: GridSize | null =
    options.gridSize && options.gridSize !== 'auto'
      ? options.gridSize
      : selectSmallestGridSize(comp.data.length, tier, ecc);

  if (!gridSize) {
    throw new Error(
      `Compressed payload (${comp.data.length} B) exceeds maximum single-frame capacity for ${tier}-${ecc}. Switch to Fountain Stream mode!`
    );
  }

  return buildFrameFromPayload({
    encodedPayload: comp.data,
    rawInputBytes: rawBytes.length,
    usedCompression: comp.method,
    compressionRatio: comp.ratio,
    mode: 'static-text',
    metaA: rawCrc,
    metaB: 0,
    payloadLenField: comp.data.length,
    tier,
    ecc,
    gridSize,
  });
}

/**
 * Encodes an arbitrary binary file (with preserved filename & MIME type) into a single static Q64 frame.
 */
export function encodeStaticFile(
  bytes: Uint8Array,
  filename: string,
  mimeType: string,
  options: EncodeOptions = {}
): Q64EncodedFrame {
  const tier: ColorTier = options.tier ?? 'Q16';
  const ecc: EccLevel = options.ecc ?? 'M';
  const compression: CompressionMode = options.compression ?? 'auto';

  const envelope = packFileEnvelope(bytes, filename, mimeType);
  const envCrc = crc32(envelope);
  const comp = compressPayload(envelope, compression);

  const gridSize: GridSize | null =
    options.gridSize && options.gridSize !== 'auto'
      ? options.gridSize
      : selectSmallestGridSize(comp.data.length, tier, ecc);

  if (!gridSize) {
    throw new Error(
      `Compressed file (${comp.data.length} B) exceeds maximum single-frame capacity for ${tier}-${ecc}. Use Fountain Stream mode!`
    );
  }

  return buildFrameFromPayload({
    encodedPayload: comp.data,
    rawInputBytes: bytes.length,
    usedCompression: comp.method,
    compressionRatio: comp.ratio,
    mode: 'static-file',
    metaA: envCrc,
    metaB: 1,
    payloadLenField: comp.data.length,
    tier,
    ecc,
    gridSize,
  });
}

/**
 * Encodes one droplet packet from a FountainEncoder into a Q64 frame.
 */
export function encodeFountainFrame(
  fountain: FountainEncoder,
  packetIndex: number,
  options: { tier?: ColorTier; ecc?: EccLevel; gridSize: GridSize }
): Q64EncodedFrame {
  const tier: ColorTier = options.tier ?? 'Q16';
  const ecc: EccLevel = options.ecc ?? 'M';
  const gridSize = options.gridSize;
  const pkt = fountain.getPacket(packetIndex);
  const metaA = (((fountain.streamId & 0xffff) << 16) | (pkt.packetIndex & 0xffff)) >>> 0;

  return buildFrameFromPayload({
    encodedPayload: pkt.data,
    rawInputBytes: pkt.data.length,
    usedCompression: 'none',
    compressionRatio: 1,
    mode: 'fountain-packet',
    metaA,
    metaB: fountain.fileCrc16 & 0xffff,
    payloadLenField: fountain.totalFileBytes,
    tier,
    ecc,
    gridSize,
    fountain: {
      streamId: fountain.streamId,
      packetIndex: pkt.packetIndex,
      totalChunks: fountain.totalChunks,
      chunkSize: fountain.chunkSize,
      totalFileBytes: fountain.totalFileBytes,
      systematic: pkt.systematic,
    },
  });
}

/**
 * Renders a Q64EncodedFrame to a pure RGBA RawImage buffer (zero DOM dependency).
 */
export function renderQ64ToImageData(
  frame: Q64EncodedFrame,
  cellPx = 6,
  quietCells = 4
): RawImage {
  const N = frame.gridSize;
  const totalCells = N + quietCells * 2;
  const size = totalCells * cellPx;
  const data = new Uint8ClampedArray(size * size * 4);
  data.fill(255);

  const colors = frame.cellColors;
  for (let r = 0; r < N; r++) {
    const y0 = (r + quietCells) * cellPx;
    for (let c = 0; c < N; c++) {
      const col = colors[r * N + c];
      const cr = (col >>> 16) & 0xff;
      const cg = (col >>> 8) & 0xff;
      const cb = col & 0xff;
      const x0 = (c + quietCells) * cellPx;

      for (let dy = 0; dy < cellPx; dy++) {
        let idx = ((y0 + dy) * size + x0) * 4;
        for (let dx = 0; dx < cellPx; dx++) {
          data[idx] = cr;
          data[idx + 1] = cg;
          data[idx + 2] = cb;
          data[idx + 3] = 255;
          idx += 4;
        }
      }
    }
  }

  return { data, width: size, height: size };
}

/**
 * Renders a Q64EncodedFrame onto an HTMLCanvasElement crisply.
 */
export function renderQ64ToCanvas(
  frame: Q64EncodedFrame,
  canvas: HTMLCanvasElement,
  targetPx = 768,
  quietCells = 4
): void {
  const totalCells = frame.gridSize + quietCells * 2;
  const cellPx = Math.max(2, Math.round(targetPx / totalCells));
  const raw = renderQ64ToImageData(frame, cellPx, quietCells);
  canvas.width = raw.width;
  canvas.height = raw.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const imgData = new ImageData(new Uint8ClampedArray(raw.data), raw.width, raw.height);
  ctx.putImageData(imgData, 0, 0);
}

/**
 * Exports a lossless crisp SVG representation of a Q64 code.
 */
export function renderQ64ToSVG(frame: Q64EncodedFrame, quietCells = 4): string {
  const N = frame.gridSize;
  const total = N + quietCells * 2;
  const parts: string[] = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${total} ${total}" shape-rendering="crispEdges">`,
    `<rect width="${total}" height="${total}" fill="#ffffff"/>`,
  ];

  const colors = frame.cellColors;
  for (let r = 0; r < N; r++) {
    let c = 0;
    while (c < N) {
      const col = colors[r * N + c];
      let run = 1;
      while (c + run < N && colors[r * N + c + run] === col) {
        run++;
      }
      if (col !== 0xffffff) {
        const { r: rr, g: gg, b: bb } = uint32ToRgb(col);
        const hex =
          '#' +
          rr.toString(16).padStart(2, '0') +
          gg.toString(16).padStart(2, '0') +
          bb.toString(16).padStart(2, '0');
        parts.push(
          `<rect x="${c + quietCells}" y="${r + quietCells}" width="${run}" height="1" fill="${hex}"/>`
        );
      }
      c += run;
    }
  }
  parts.push('</svg>');
  return parts.join('');
}
