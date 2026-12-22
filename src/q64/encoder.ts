/**
 * Q64 High-Capacity Optical Matrix Encoder & Multi-Target Renderer (ImageData / Canvas / SVG).
 */

import { compressPayload, packFileEnvelope, utf8Encode } from './compression';
import type { FountainEncoder } from './fountain';
import { crc32 } from './gf256';
import {
  createSymbolMask,
  encodeHeaderBytes,
  getCapacityBreakdown,
  getGridLayout,
  paintStructuralCells,
  planRsBlocks,
  selectSmallestGridSize,
} from './layout';
import { CONSTELLATIONS, uint32ToRgb } from './oklab';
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

/**
 * Core frame assembly: RS encodes payload bytes across balanced blocks, interleaves bytes across blocks,
 * maps to Gray-coded Oklab constellation symbols, XOR-masks, and paints the complete Q64 matrix.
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
  const rsPlan = planRsBlocks(capacity.rawCapacityBytes, ecc);

  if (encodedPayload.length > rsPlan.totalNetBytes) {
    throw new Error(
      `Payload (${encodedPayload.length} B) exceeds Q64 ${tier}-${gridSize}-${ecc} net capacity (${rsPlan.totalNetBytes} B)`
    );
  }

  // Pad payload cleanly to exact net byte capacity using deterministic pseudo-noise
  // (keeps unused tail spectrally balanced rather than repeating zero-color runs)
  const paddedData = new Uint8Array(rsPlan.totalNetBytes);
  paddedData.set(encodedPayload, 0);
  let padState = (0x513640a9 ^ encodedPayload.length ^ metaA) >>> 0 || 1;
  for (let i = encodedPayload.length; i < paddedData.length; i++) {
    padState ^= padState << 13;
    padState ^= padState >>> 17;
    padState ^= padState << 5;
    paddedData[i] = padState & 0xff;
  }

  // Encode each Reed-Solomon block
  const blocks: Uint8Array[] = [];
  let offset = 0;
  for (let b = 0; b < rsPlan.blockCount; b++) {
    const k = rsPlan.dataLengths[b];
    const p = rsPlan.parityLengths[b];
    const slice = paddedData.subarray(offset, offset + k);
    blocks.push(rsEncode(slice, p));
    offset += k;
  }

  // Interleave bytes round-robin across RS blocks (in addition to Golden-Stride 2D spatial interleaving)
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

  // Pack bytes into color symbols and apply spectral whitening XOR mask
  const rawSymbols = bytesToSymbols(interleavedBytes, cons.bitsPerCell, layout.rawDataCount);
  const mask = createSymbolMask(gridSize, tier, layout.rawDataCount);

  const cellColors = new Uint32Array(gridSize * gridSize);
  for (let i = 0; i < layout.rawDataCount; i++) {
    const maskedSym = rawSymbols[i] ^ mask[i];
    const physIdx = layout.interleavedDataIndices[i];
    cellColors[physIdx] = cons.rgbUint32[maskedSym];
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
  const tier: ColorTier = options.tier ?? 'Q64';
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
  const tier: ColorTier = options.tier ?? 'Q64';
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

  // Fill white quiet-zone background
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

  // Run-length horizontal merge per row for compact SVG output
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
