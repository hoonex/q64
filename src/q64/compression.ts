/**
 * Q64 Adaptive Compression & Structured Payload Container.
 *
 * Automatically evaluates:
 *  1. Raw (no compression — best for already-compressed WebP/AVIF/ZIP/MP3)
 *  2. Deflate Level 9 (via fflate)
 *  3. Pre-Shared Smart Dictionary + Deflate Level 9 (replaces high-frequency HTML/JSON/URL/JS/KO-EN tokens)
 * Always selects the strictly smallest byte representation so payloads NEVER inflate.
 */

import { deflateSync, inflateSync } from 'fflate';
import type { CompressionMode, DecodedStaticPayload } from './types';

/**
 * Compact shared token dictionary for Q64 'dict-deflate' mode.
 * Uses escape byte 0x1E (Record Separator) + 1-byte token index (0x20..0x7E) for lossless pre-compression.
 * Particularly effective on short-to-medium URLs, JSON, HTML/JS mini-apps, Markdown, and Korean/English text.
 */
const ESC = 0x1e;
const DICT_TOKENS: readonly string[] = [
  'https://',
  'http://',
  'www.',
  '<!DOCTYPE html>',
  '<html lang="',
  '<meta charset="UTF-8">',
  '<style>',
  '</style>',
  '<script>',
  '</script>',
  '<div class="',
  '</div>',
  '<span>',
  '</span>',
  'function ',
  'const ',
  'return ',
  'document.',
  'querySelector',
  'addEventListener',
  'background:',
  'border-radius:',
  'display:flex;',
  'application/json',
  'content-type',
  '": "',
  '","',
  '{"',
  '"}',
  'true',
  'false',
  'null',
  '합니다',
  '있습니다',
  '입니다',
  '하는 ',
  '에서 ',
  '으로 ',
  '데이터',
  '코드',
  '이미지',
  '시스템',
  '프로토콜',
  '알고리즘',
  '오류정정',
  '압축',
  '카메라',
  '스캔',
  '전송',
  '복원',
  '    ',
  '\r\n',
  'the ',
  'and ',
  'that ',
  'with ',
  'from ',
  'this ',
  'for ',
  'tion',
  'ment',
  'ing ',
  '.com/',
  '.org/',
  'index.html',
];

const encoder = new TextEncoder();
const decoder = new TextDecoder();

const DICT_BYTES: Uint8Array[] = DICT_TOKENS.map((t) => encoder.encode(t));

function dictPreEncode(input: Uint8Array): Uint8Array {
  const out: number[] = [];
  let i = 0;
  const n = input.length;

  while (i < n) {
    if (input[i] === ESC) {
      // Escape literal 0x1E as 0x1E 0x00
      out.push(ESC, 0x00);
      i++;
      continue;
    }

    let matched = -1;
    let matchedLen = 0;
    for (let t = 0; t < DICT_BYTES.length; t++) {
      const tok = DICT_BYTES[t];
      const len = tok.length;
      if (len <= matchedLen || i + len > n) continue;
      let eq = true;
      for (let k = 0; k < len; k++) {
        if (input[i + k] !== tok[k]) {
          eq = false;
          break;
        }
      }
      if (eq) {
        matched = t;
        matchedLen = len;
      }
    }

    if (matched >= 0 && matchedLen > 2) {
      out.push(ESC, 0x20 + matched);
      i += matchedLen;
    } else {
      out.push(input[i]);
      i++;
    }
  }
  return new Uint8Array(out);
}

function dictPreDecode(input: Uint8Array): Uint8Array {
  const out: number[] = [];
  let i = 0;
  const n = input.length;

  while (i < n) {
    if (input[i] === ESC && i + 1 < n) {
      const code = input[i + 1];
      if (code === 0x00) {
        out.push(ESC);
      } else {
        const idx = code - 0x20;
        if (idx >= 0 && idx < DICT_BYTES.length) {
          const tok = DICT_BYTES[idx];
          for (let k = 0; k < tok.length; k++) out.push(tok[k]);
        }
      }
      i += 2;
    } else {
      out.push(input[i]);
      i++;
    }
  }
  return new Uint8Array(out);
}

export interface CompressionOutcome {
  data: Uint8Array;
  method: Exclude<CompressionMode, 'auto'>;
  ratio: number;
}

export function compressPayload(
  raw: Uint8Array,
  mode: CompressionMode = 'auto'
): CompressionOutcome {
  if (mode === 'none' || raw.length === 0) {
    return { data: raw, method: 'none', ratio: 1 };
  }

  if (mode === 'deflate') {
    const def = deflateSync(raw, { level: 9 });
    return { data: def, method: 'deflate', ratio: raw.length / Math.max(1, def.length) };
  }

  if (mode === 'dict-deflate') {
    const pre = dictPreEncode(raw);
    const def = deflateSync(pre, { level: 9 });
    return { data: def, method: 'dict-deflate', ratio: raw.length / Math.max(1, def.length) };
  }

  // 'auto': benchmark all 3 and pick strictly smallest
  let bestData: Uint8Array = raw;
  let bestMethod: Exclude<CompressionMode, 'auto'> = 'none';

  const def = deflateSync(raw, { level: 9 });
  if (def.length < bestData.length) {
    bestData = def;
    bestMethod = 'deflate';
  }

  // Run dictionary pre-transform on payloads up to 256 KB (very fast)
  if (raw.length <= 262144) {
    const pre = dictPreEncode(raw);
    const dictDef = deflateSync(pre, { level: 9 });
    if (dictDef.length < bestData.length) {
      bestData = dictDef;
      bestMethod = 'dict-deflate';
    }
  }

  return {
    data: bestData,
    method: bestMethod,
    ratio: raw.length / Math.max(1, bestData.length),
  };
}

export function decompressPayload(
  data: Uint8Array,
  method: Exclude<CompressionMode, 'auto'>
): Uint8Array {
  if (method === 'none') return data;
  const inflated = inflateSync(data);
  if (method === 'deflate') return inflated;
  return dictPreDecode(inflated);
}

/**
 * Packages a file envelope: [nameLen: u16][mimeLen: u16][nameBytes][mimeBytes][fileBytes]
 */
export function packFileEnvelope(bytes: Uint8Array, filename: string, mimeType: string): Uint8Array {
  const nameBytes = encoder.encode(filename.slice(0, 200));
  const mimeBytes = encoder.encode(mimeType.slice(0, 120));
  const out = new Uint8Array(4 + nameBytes.length + mimeBytes.length + bytes.length);
  out[0] = (nameBytes.length >>> 8) & 0xff;
  out[1] = nameBytes.length & 0xff;
  out[2] = (mimeBytes.length >>> 8) & 0xff;
  out[3] = mimeBytes.length & 0xff;
  out.set(nameBytes, 4);
  out.set(mimeBytes, 4 + nameBytes.length);
  out.set(bytes, 4 + nameBytes.length + mimeBytes.length);
  return out;
}

export function unpackFileEnvelope(envelope: Uint8Array): DecodedStaticPayload {
  if (envelope.length < 4) {
    return { kind: 'file', bytes: envelope, filename: 'decoded.bin', mimeType: 'application/octet-stream' };
  }
  const nameLen = (envelope[0] << 8) | envelope[1];
  const mimeLen = (envelope[2] << 8) | envelope[3];
  const headerEnd = 4 + nameLen + mimeLen;
  if (headerEnd > envelope.length) {
    return { kind: 'file', bytes: envelope, filename: 'decoded.bin', mimeType: 'application/octet-stream' };
  }
  const filename = decoder.decode(envelope.subarray(4, 4 + nameLen)) || 'decoded.bin';
  const mimeType =
    decoder.decode(envelope.subarray(4 + nameLen, headerEnd)) || 'application/octet-stream';
  const bytes = envelope.slice(headerEnd);
  return { kind: 'file', bytes, filename, mimeType };
}

export function utf8Encode(text: string): Uint8Array {
  return encoder.encode(text);
}

export function utf8Decode(bytes: Uint8Array): string {
  return decoder.decode(bytes);
}
