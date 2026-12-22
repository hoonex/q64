/**
 * Q64 Automatic Rateless Fountain Stream Engine (Systematic + RLNC over GF(256)).
 *
 * How it works:
 *  - Splits any arbitrarily large file into K equal-sized source blocks (sized to fit one Q64 frame).
 *  - Packet index 0 .. K-1: emits clean systematic source blocks (0% overhead if no frames are dropped).
 *  - Packet index >= K: emits deterministic PRNG-seeded GF(256) random linear combinations of all K blocks!
 *  - Receiver runs incremental GF(256) Gaussian Elimination:
 *      - Join at ANY moment, drop ANY frames, scan in ANY order.
 *      - The instant K linearly independent frames arrive (~K to K+1 total), exact back-substitution
 *        reconstructs the original file byte-for-byte!
 *
 * Compared to binary LT/Luby codes (5-15% overhead), GF(256) RLNC achieves <0.4% overhead!
 */

import { crc16, gfDiv, gfInv, gfMul } from './gf256';
import type { DecodedFountainPacket } from './types';

/** Deterministic xorshift32 PRNG seeded by (streamId, packetIndex) for GF(256) coefficients */
export function generateRlncCoefficients(
  streamId: number,
  packetIndex: number,
  totalChunks: number
): Uint8Array {
  const coeffs = new Uint8Array(totalChunks);
  if (packetIndex < totalChunks) {
    coeffs[packetIndex] = 1;
    return coeffs;
  }

  let s =
    ((0x9e3779b9 ^ (streamId * 0x85ebca6b) ^ (packetIndex * 0xc2b2ae35)) >>> 0) ||
    0x64f00119;
  for (let i = 0; i < totalChunks; i++) {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    // Non-zero coefficient in 1..255 gives maximum rank probability (>99.6% at exact K!)
    coeffs[i] = ((s >>> 0) % 255) + 1;
  }
  return coeffs;
}

export class FountainEncoder {
  public readonly streamId: number;
  public readonly totalFileBytes: number;
  public readonly chunkSize: number;
  public readonly totalChunks: number;
  public readonly fileCrc16: number;
  private readonly chunks: Uint8Array[];
  private nextPacketIndex = 0;

  constructor(data: Uint8Array, chunkSize: number, streamId?: number) {
    if (chunkSize <= 0) throw new Error('chunkSize must be positive');
    this.totalFileBytes = data.length;
    this.chunkSize = chunkSize;
    this.totalChunks = Math.max(1, Math.ceil(data.length / chunkSize));
    this.fileCrc16 = crc16(data);
    this.streamId =
      streamId !== undefined
        ? streamId & 0xffff
        : (this.fileCrc16 ^ (data.length & 0xffff) ^ 0x6401) & 0xffff;

    this.chunks = [];
    for (let i = 0; i < this.totalChunks; i++) {
      const slice = new Uint8Array(chunkSize);
      const start = i * chunkSize;
      const end = Math.min(data.length, start + chunkSize);
      if (start < end) {
        slice.set(data.subarray(start, end), 0);
      }
      this.chunks.push(slice);
    }
  }

  /** Generates the next droplet packet (systematic for 0..K-1, rateless GF(256) RLNC for >= K) */
  public nextPacket(): {
    packetIndex: number;
    systematic: boolean;
    data: Uint8Array;
  } {
    const idx = this.nextPacketIndex;
    this.nextPacketIndex = (this.nextPacketIndex + 1) & 0xffff;
    return this.getPacket(idx);
  }

  public getPacket(packetIndex: number): {
    packetIndex: number;
    systematic: boolean;
    data: Uint8Array;
  } {
    const idx = packetIndex & 0xffff;
    if (idx < this.totalChunks) {
      return {
        packetIndex: idx,
        systematic: true,
        data: new Uint8Array(this.chunks[idx]),
      };
    }

    const coeffs = generateRlncCoefficients(this.streamId, idx, this.totalChunks);
    const out = new Uint8Array(this.chunkSize);
    for (let k = 0; k < this.totalChunks; k++) {
      const c = coeffs[k];
      if (c === 0) continue;
      const chunk = this.chunks[k];
      if (c === 1) {
        for (let b = 0; b < this.chunkSize; b++) out[b] ^= chunk[b];
      } else {
        for (let b = 0; b < this.chunkSize; b++) {
          out[b] ^= gfMul(c, chunk[b]);
        }
      }
    }

    return {
      packetIndex: idx,
      systematic: false,
      data: out,
    };
  }
}

export interface FountainDecodeStatus {
  streamId: number;
  totalChunks: number;
  chunkSize: number;
  totalFileBytes: number;
  rank: number;
  receivedPackets: number;
  usefulPackets: number;
  duplicateOrDependent: number;
  progress: number;
  complete: boolean;
  crcValid?: boolean;
  data?: Uint8Array;
}

/**
 * Incremental GF(256) Gaussian Elimination Decoder.
 * Maintains an upper-triangular pivot table keyed by leading non-zero column index.
 */
export class FountainDecoder {
  public readonly streamId: number;
  public readonly totalChunks: number;
  public readonly chunkSize: number;
  public readonly totalFileBytes: number;
  public readonly fileCrc16: number;

  private readonly pivotCoeffs: (Uint8Array | null)[];
  private readonly pivotPayloads: (Uint8Array | null)[];
  private readonly seenPackets = new Set<number>();

  private rank = 0;
  private receivedPackets = 0;
  private usefulPackets = 0;
  private duplicateOrDependent = 0;
  private reconstructed: Uint8Array | null = null;
  private crcValid: boolean | undefined;

  constructor(meta: {
    streamId: number;
    totalChunks: number;
    chunkSize: number;
    totalFileBytes: number;
    fileCrc16: number;
  }) {
    this.streamId = meta.streamId;
    this.totalChunks = meta.totalChunks;
    this.chunkSize = meta.chunkSize;
    this.totalFileBytes = meta.totalFileBytes;
    this.fileCrc16 = meta.fileCrc16;

    this.pivotCoeffs = new Array(meta.totalChunks).fill(null);
    this.pivotPayloads = new Array(meta.totalChunks).fill(null);
  }

  public addPacket(packet: DecodedFountainPacket): FountainDecodeStatus {
    this.receivedPackets++;

    if (this.reconstructed) {
      return this.getStatus();
    }

    if (this.seenPackets.has(packet.packetIndex)) {
      this.duplicateOrDependent++;
      return this.getStatus();
    }
    this.seenPackets.add(packet.packetIndex);

    const coeffs = generateRlncCoefficients(
      this.streamId,
      packet.packetIndex,
      this.totalChunks
    );
    const payload = new Uint8Array(this.chunkSize);
    payload.set(packet.data.subarray(0, this.chunkSize));

    // Reduce against existing pivots
    let pivotCol = -1;
    for (let col = 0; col < this.totalChunks; col++) {
      const c = coeffs[col];
      if (c === 0) continue;

      const existingCoeff = this.pivotCoeffs[col];
      if (existingCoeff !== null) {
        const existingPayload = this.pivotPayloads[col]!;
        // Row operation: row ^= c * existing (since existing[col] === 1)
        if (c === 1) {
          for (let j = col; j < this.totalChunks; j++) coeffs[j] ^= existingCoeff[j];
          for (let b = 0; b < this.chunkSize; b++) payload[b] ^= existingPayload[b];
        } else {
          for (let j = col; j < this.totalChunks; j++) {
            const ec = existingCoeff[j];
            if (ec !== 0) coeffs[j] ^= gfMul(c, ec);
          }
          for (let b = 0; b < this.chunkSize; b++) {
            const ep = existingPayload[b];
            if (ep !== 0) payload[b] ^= gfMul(c, ep);
          }
        }
      } else {
        pivotCol = col;
        break;
      }
    }

    if (pivotCol < 0) {
      // Linearly dependent packet
      this.duplicateOrDependent++;
      return this.getStatus();
    }

    // Normalize pivot row so coeffs[pivotCol] === 1
    const lead = coeffs[pivotCol];
    if (lead !== 1) {
      const inv = gfInv(lead);
      for (let j = pivotCol; j < this.totalChunks; j++) {
        if (coeffs[j] !== 0) coeffs[j] = gfMul(coeffs[j], inv);
      }
      for (let b = 0; b < this.chunkSize; b++) {
        if (payload[b] !== 0) payload[b] = gfMul(payload[b], inv);
      }
    }

    this.pivotCoeffs[pivotCol] = coeffs;
    this.pivotPayloads[pivotCol] = payload;
    this.rank++;
    this.usefulPackets++;

    if (this.rank === this.totalChunks) {
      this.backSubstitute();
    }

    return this.getStatus();
  }

  private backSubstitute(): void {
    // Eliminate upper-triangular entries from bottom to top
    for (let col = this.totalChunks - 1; col >= 0; col--) {
      const pPayload = this.pivotPayloads[col]!;
      for (let row = 0; row < col; row++) {
        const rCoeffs = this.pivotCoeffs[row]!;
        const factor = rCoeffs[col];
        if (factor === 0) continue;
        const rPayload = this.pivotPayloads[row]!;
        if (factor === 1) {
          for (let b = 0; b < this.chunkSize; b++) rPayload[b] ^= pPayload[b];
        } else {
          for (let b = 0; b < this.chunkSize; b++) {
            const pb = pPayload[b];
            if (pb !== 0) rPayload[b] ^= gfMul(factor, pb);
          }
        }
        rCoeffs[col] = 0;
      }
    }

    // Assemble final exact byte buffer
    const out = new Uint8Array(this.totalFileBytes);
    for (let i = 0; i < this.totalChunks; i++) {
      const start = i * this.chunkSize;
      const len = Math.min(this.chunkSize, this.totalFileBytes - start);
      if (len > 0) {
        out.set(this.pivotPayloads[i]!.subarray(0, len), start);
      }
    }
    this.reconstructed = out;
    this.crcValid = crc16(out) === this.fileCrc16;
  }

  public getStatus(): FountainDecodeStatus {
    return {
      streamId: this.streamId,
      totalChunks: this.totalChunks,
      chunkSize: this.chunkSize,
      totalFileBytes: this.totalFileBytes,
      rank: this.rank,
      receivedPackets: this.receivedPackets,
      usefulPackets: this.usefulPackets,
      duplicateOrDependent: this.duplicateOrDependent,
      progress: this.rank / this.totalChunks,
      complete: this.reconstructed !== null,
      crcValid: this.crcValid,
      data: this.reconstructed ?? undefined,
    };
  }
}

// Keep unused gfDiv check clean if needed
void gfDiv;
