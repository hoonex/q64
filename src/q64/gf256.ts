/**
 * Galois Field GF(2^8) arithmetic with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D).
 * Shared by Q64 Reed-Solomon Soft-Erasure ECC and GF(256) Rateless Fountain Codes.
 */

const PRIM = 0x11d;
export const GF_EXP = new Uint8Array(512);
export const GF_LOG = new Uint8Array(256);

(function initTables() {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) {
      x ^= PRIM;
    }
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

export function gfAdd(a: number, b: number): number {
  return a ^ b;
}

export function gfSub(a: number, b: number): number {
  return a ^ b;
}

export function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

export function gfDiv(a: number, b: number): number {
  if (b === 0) throw new Error('GF(256) division by zero');
  if (a === 0) return 0;
  return GF_EXP[(GF_LOG[a] + 255 - GF_LOG[b]) % 255];
}

export function gfPow(a: number, power: number): number {
  if (power === 0) return 1;
  if (a === 0) return 0;
  const p = ((GF_LOG[a] * power) % 255 + 255) % 255;
  return GF_EXP[p];
}

export function gfInv(a: number): number {
  if (a === 0) throw new Error('GF(256) inverse of zero');
  return GF_EXP[255 - GF_LOG[a]];
}

/** Polynomials represented with highest degree at index 0: p[0]*x^(n-1) + ... + p[n-1] */
export function polyScale(p: Uint8Array, x: number): Uint8Array {
  const out = new Uint8Array(p.length);
  if (x === 0) return out;
  for (let i = 0; i < p.length; i++) {
    out[i] = gfMul(p[i], x);
  }
  return out;
}

export function polyAdd(p: Uint8Array, q: Uint8Array): Uint8Array {
  const len = Math.max(p.length, q.length);
  const out = new Uint8Array(len);
  for (let i = 0; i < p.length; i++) {
    out[i + len - p.length] = p[i];
  }
  for (let i = 0; i < q.length; i++) {
    out[i + len - q.length] ^= q[i];
  }
  return out;
}

export function polyMul(p: Uint8Array, q: Uint8Array): Uint8Array {
  const out = new Uint8Array(p.length + q.length - 1);
  for (let j = 0; j < q.length; j++) {
    const qj = q[j];
    if (qj === 0) continue;
    for (let i = 0; i < p.length; i++) {
      out[i + j] ^= gfMul(p[i], qj);
    }
  }
  return out;
}

export function polyEval(p: Uint8Array, x: number): number {
  let y = p[0];
  for (let i = 1; i < p.length; i++) {
    y = gfMul(y, x) ^ p[i];
  }
  return y;
}

/** Low-degree-first polynomial multiplication: a[0] + a[1]*x + ... */
export function polyMulAsc(a: Uint8Array, b: Uint8Array): Uint8Array {
  const out = new Uint8Array(a.length + b.length - 1);
  for (let i = 0; i < a.length; i++) {
    if (a[i] === 0) continue;
    for (let j = 0; j < b.length; j++) {
      out[i + j] ^= gfMul(a[i], b[j]);
    }
  }
  return out;
}

/** Low-degree-first polynomial evaluation: a[0] + a[1]*x + a[2]*x^2 + ... */
export function polyEvalAsc(a: Uint8Array, x: number): number {
  let acc = 0;
  let xp = 1;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== 0) acc ^= gfMul(a[i], xp);
    xp = gfMul(xp, x);
  }
  return acc;
}

/** CRC-16-CCITT (0x1021, init 0xFFFF) */
export function crc16(data: Uint8Array, start = 0, end = data.length): number {
  let crc = 0xffff;
  for (let i = start; i < end; i++) {
    crc ^= data[i] << 8;
    for (let b = 0; b < 8; b++) {
      crc = (crc & 0x8000) ? ((crc << 1) ^ 0x1021) & 0xffff : (crc << 1) & 0xffff;
    }
  }
  return crc;
}

const CRC32_TABLE = new Uint32Array(256);
(function initCrc32() {
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    CRC32_TABLE[i] = c >>> 0;
  }
})();

/** Standard IEEE 802.3 CRC-32 */
export function crc32(data: Uint8Array, start = 0, end = data.length): number {
  let crc = 0xffffffff;
  for (let i = start; i < end; i++) {
    crc = CRC32_TABLE[(crc ^ data[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}
