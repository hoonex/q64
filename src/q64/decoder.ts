/**
 * Q64 End-to-End Optical Decoder.
 *
 * Pipeline:
 *  ImageData -> Adaptive Finder Detection -> Projective Homography -> Dual Monochrome RS Header Lock
 *  -> Distributed Local Micro-Pilot Color & Micro-Mesh Calibration -> Oklab Soft-Decision Demodulation
 *  -> De-Mask -> 2D Golden-Stride De-Interleave -> Soft-Erasure Reed-Solomon (2x burst recovery!)
 *  -> CRC-32 Verify -> Adaptive Decompress -> Text / File / Fountain Packet + Full Telemetry HUD Data!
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
} from './layout';
import { CONSTELLATIONS, demodulateOptical } from './oklab';
import { rsDecodeSoft } from './rs';
import type {
  ConstellationSample,
  DecodeResult,
  DecodedFountainPacket,
  DecodedStaticPayload,
  DecodeTelemetry,
} from './types';
import { createHomographyCellSampler, lockQ64Geometry } from './vision';

/**
 * Repacks symbol stream + per-symbol Oklab confidences into byte stream + per-byte minimum confidences.
 * Any byte touching a low-confidence glare/smudge cell automatically inherits that low confidence
 * so Soft-Erasure Reed-Solomon targets it first!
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

/**
 * Decodes any raw RGBA image (live camera frame, uploaded PNG, or channel-stressed test image).
 */
export function decodeQ64ImageData(img: RawImage): DecodeResult {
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
  const cons = CONSTELLATIONS[header.tier];
  const sampler = createHomographyCellSampler(img, homography);

  // Build spatially-varying local color & micro-mesh calibration field from distributed 2x3 micro-pilots
  const calField = buildCalibrationField(layout, sampler, true);

  // Demodulate all data cells in logical (Golden-Stride interleaved) order
  const M = layout.rawDataCount;
  const mask = createSymbolMask(N, header.tier, M);
  const symbols = new Uint8Array(M);
  const symConfidences = new Float32Array(M);
  const confidenceMap = new Float32Array(N * N);
  confidenceMap.fill(1.0);

  // Subsample up to 480 points evenly for the Constellation HUD scatter plot
  const sampleStride = Math.max(1, Math.floor(M / 480));
  const constellationSamples: ConstellationSample[] = [];
  let confSum = 0;

  for (let i = 0; i < M; i++) {
    const physIdx = layout.interleavedDataIndices[i];
    const r = Math.floor(physIdx / N);
    const c = physIdx % N;

    const { rawLab, calibratedLab, calibratedLinear } = calibrateCellColor(calField, r, c, sampler);
    const demod = demodulateOptical(calibratedLinear, header.tier);

    symbols[i] = demod.symbol ^ mask[i];
    symConfidences[i] = demod.confidence;
    confidenceMap[physIdx] = demod.confidence;
    confSum += demod.confidence;

    if (i % sampleStride === 0 && constellationSamples.length < 480) {
      constellationSamples.push({
        rawLab,
        calibratedLab,
        symbol: demod.symbol,
        confidence: demod.confidence,
      });
    }
  }

  // Convert demodulated symbols + soft confidences into interleaved RS bytes
  const capacity = getCapacityBreakdown(N, header.tier, header.ecc);
  const rsPlan = planRsBlocks(capacity.rawCapacityBytes, header.ecc);
  const { bytes: interleavedBytes, byteConfidences: interleavedConf } =
    symbolsToBytesWithConfidence(symbols, symConfidences, cons.bitsPerCell, rsPlan.totalRawBytes);

  // De-interleave into individual RS codewords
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

  // Decode each RS block using Soft-Decision Multi-Pass Erasure RS!
  const recoveredNet = new Uint8Array(rsPlan.totalNetBytes);
  let outOffset = 0;
  let totalErrors = 0;
  let totalErasures = 0;
  let softErasureTriggered = false;
  let failedBlocks = 0;

  for (let b = 0; b < rsPlan.blockCount; b++) {
    const res = rsDecodeSoft(blockData[b], blockConf[b], rsPlan.parityLengths[b]);
    if (!res.ok) {
      failedBlocks++;
    } else {
      recoveredNet.set(res.data, outOffset);
      totalErrors += res.errorsCorrected;
      totalErasures += res.erasuresCorrected;
      if (res.usedSoftErasures) softErasureTriggered = true;
    }
    outOffset += rsPlan.dataLengths[b];
  }

  const decodeMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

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
    rsErrorsCorrected: totalErrors,
    rsErasuresCorrected: totalErasures,
    softErasureTriggered,
    crcValid: false,
  };

  if (failedBlocks > 0) {
    return {
      ok: false,
      error: `Reed-Solomon 오류정정 한계 초과 (${failedBlocks}/${rsPlan.blockCount} 블록 복구 실패). 더 강인한 티어(Q16/Q32)나 높은 ECC를 사용해보세요.`,
      header,
      telemetry: baseTelemetry,
    };
  }

  // Handle Fountain Stream Packet mode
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
      telemetry: { ...baseTelemetry, crcValid: true },
    };
  }

  // Static mode (text or file)
  if (header.payloadLen > recoveredNet.length) {
    return {
      ok: false,
      error: `손상된 페이로드 길이 (${header.payloadLen} > ${recoveredNet.length})`,
      header,
      telemetry: baseTelemetry,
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
      telemetry: baseTelemetry,
    };
  }

  const computedCrc = crc32(rawBytes);
  const crcValid = computedCrc === header.metaA;
  baseTelemetry.crcValid = crcValid;

  if (!crcValid) {
    return {
      ok: false,
      error: `CRC-32 무결성 검증 실패 (expected 0x${header.metaA.toString(16)}, got 0x${computedCrc.toString(16)})`,
      header,
      telemetry: baseTelemetry,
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

  return {
    ok: true,
    header,
    payload,
    telemetry: baseTelemetry,
  };
}
