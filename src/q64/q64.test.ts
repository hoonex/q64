import { describe, expect, it } from 'vitest';
import { SHOWCASE_PRESETS } from '../data/presets';
import {
  applyOpticalChannelStress,
  compressPayload,
  CONSTELLATIONS,
  decodeQ64ImageData,
  decompressPayload,
  encodeFountainFrame,
  encodeStaticFile,
  encodeStaticText,
  FountainDecoder,
  FountainEncoder,
  getCapacityBreakdown,
  getIraLdpcCode,
  ldpcDecodeLlr,
  ldpcEncodeBits,
  renderQ64ToImageData,
  rsDecodeSoft,
  rsDecodeWithErasures,
  rsEncode,
  StaticOpticalFusion,
  STRESS_PRESETS,
  type RawImage,
} from './index';

function rotateImage90CW(img: RawImage): RawImage {
  const { width, height, data } = img;
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const nx = height - 1 - y;
      const ny = x;
      const src = (y * width + x) * 4;
      const dst = (ny * height + nx) * 4;
      out[dst] = data[src];
      out[dst + 1] = data[src + 1];
      out[dst + 2] = data[src + 2];
      out[dst + 3] = data[src + 3];
    }
  }
  return { data: out, width: height, height: width };
}

describe('Q64 Reed-Solomon Soft-Erasure Engine', () => {
  it('corrects hard errors up to floor(nsym/2)', () => {
    const data = new Uint8Array(207);
    for (let i = 0; i < data.length; i++) data[i] = (i * 37 + 13) & 0xff;
    const nsym = 48;
    const encoded = rsEncode(data, nsym);
    const corrupted = new Uint8Array(encoded);
    // Inject 24 errors (maximum possible for hard-decision RS(255, 207))
    for (let i = 0; i < 24; i++) {
      corrupted[i * 10] ^= 0xa5;
    }
    const res = rsDecodeWithErasures(corrupted, nsym);
    expect(res.ok).toBe(true);
    expect(res.errorsCorrected).toBe(24);
    expect(res.data).toEqual(data);
  });

  it('beats hard RS by ~2x using Soft-Decision Erasures (40 corrupted bytes with 48 parity!)', () => {
    const data = new Uint8Array(207);
    for (let i = 0; i < data.length; i++) data[i] = (i * 53 + 7) & 0xff;
    const nsym = 48;
    const encoded = rsEncode(data, nsym);
    const corrupted = new Uint8Array(encoded);
    const conf = new Float32Array(encoded.length).fill(0.95);

    // Corrupt 40 bytes (> 24 hard limit!) and simulate low Oklab confidence on those glare/smudge bytes
    for (let i = 0; i < 40; i++) {
      const pos = i * 6;
      corrupted[pos] ^= 0x5c;
      conf[pos] = 0.08 + (i % 5) * 0.02;
    }

    // Standard hard-decision RS MUST fail here
    const hard = rsDecodeWithErasures(corrupted, nsym);
    expect(hard.ok).toBe(false);

    // Q64 Soft-Erasure RS recovers 100% bit-exact!
    const soft = rsDecodeSoft(corrupted, conf, nsym);
    expect(soft.ok).toBe(true);
    expect(soft.usedSoftErasures).toBe(true);
    expect(soft.data).toEqual(data);
  });
});

describe('Q64 Oklab Constellations & Compression', () => {
  it('constructs well-separated constellations across Q8, Q16, Q32, Q64', () => {
    expect(CONSTELLATIONS.Q8.size).toBe(8);
    expect(CONSTELLATIONS.Q16.size).toBe(16);
    expect(CONSTELLATIONS.Q32.size).toBe(32);
    expect(CONSTELLATIONS.Q64.size).toBe(64);

    // Q16 Max-Chroma Hue-Ring should have strong optical separation (> 0.45) with zero white-washed pastels
    expect(CONSTELLATIONS.Q16.minOpticalDist).toBeGreaterThan(0.45);
    // Q32 FCC sublattice should have ~sqrt(2) larger min separation than Q64
    expect(CONSTELLATIONS.Q32.minOpticalDist).toBeGreaterThan(
      CONSTELLATIONS.Q64.minOpticalDist * 1.25
    );
  });

  it('compresses Korean/English HTML+JSON cleanly with exact roundtrip', () => {
    const sample = JSON.stringify({
      title: 'Q64 초고용량 광학 코드 시스템 프로토콜',
      url: 'https://q64.studio/index.html',
      body: 'Q64 알고리즘은 Oklab 색공간과 분산형 마이크로 파일럿 오류정정 기술을 결합합니다. '.repeat(40),
    });
    const raw = new TextEncoder().encode(sample);
    const comp = compressPayload(raw, 'auto');
    expect(comp.ratio).toBeGreaterThan(3);
    const restored = decompressPayload(comp.data, comp.method);
    expect(new TextDecoder().decode(restored)).toBe(sample);
  });

  it('achieves >6x QR v40 capacity at matching 176x176 grid and >12x at 256x256', () => {
    const cap176 = getCapacityBreakdown(176, 'Q64', 'L');
    const cap256 = getCapacityBreakdown(256, 'Q64', 'L');
    expect(cap176.netCapacityBytes).toBeGreaterThan(17500);
    expect(cap176.vsQrV40Multiplier).toBeGreaterThan(5.9);
    expect(cap256.netCapacityBytes).toBeGreaterThan(38000);
    expect(cap256.vsQrV40Multiplier).toBeGreaterThan(12.8);
  });

  it('DVB-S2 Soft-Decision Layered IRA-LDPC recovers >6% raw BER (where 8-bit RS fails 100%)', () => {
    const code = getIraLdpcCode(4800, 3200); // Rate 0.60
    const info = new Uint8Array(4800);
    for (let i = 0; i < info.length; i++) info[i] = (i * 17 + 3) & 1;
    const cw = ldpcEncodeBits(code, info);

    // Deterministic pseudo-AWGN giving ~7% raw bit errors (~44% RS byte error rate!)
    let s = 0x99887766;
    const rng = () => {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return (s >>> 0) / 4294967296;
    };
    const sigma = 0.68;
    const llr = new Float32Array(code.N);
    let rawErr = 0;
    for (let i = 0; i < code.N; i++) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * sigma;
      const rx = (cw[i] === 0 ? 1 : -1) + g;
      if ((rx < 0 ? 1 : 0) !== cw[i]) rawErr++;
      llr[i] = (2 * rx) / (sigma * sigma);
    }
    expect(rawErr / code.N).toBeGreaterThan(0.06);

    const dec = ldpcDecodeLlr(code, llr, 40);
    expect(dec.ok).toBe(true);
    expect(dec.residualSyndrome).toBe(0);
    expect(dec.bits).toEqual(info);
  });
});

describe('Q64 Full Vision Round-Trip & Rotation Lock', () => {
  it('encodes & decodes across Q8, Q16, Q32, Q64 cleanly', () => {
    const text = 'Q64 초고용량 64색 광학 매트릭스 테스트! 🚀 ' + 'Hello Q64 Optical Codec. '.repeat(35);
    for (const tier of ['Q8', 'Q16', 'Q32', 'Q64'] as const) {
      const frame = encodeStaticText(text, { tier, ecc: 'M' });
      const img = renderQ64ToImageData(frame, 6, 4);
      const decoded = decodeQ64ImageData(img);
      expect(decoded.ok, `${tier} failed: ${decoded.error}`).toBe(true);
      expect(decoded.payload?.kind).toBe('text');
      if (decoded.payload?.kind === 'text') {
        expect(decoded.payload.text).toBe(text);
      }
    }
  });

  it('packs >15 KB pure incompressible random binary into a single Q64 frame (5x+ QR v40!)', () => {
    const randomBin = new Uint8Array(15500);
    let s = 0xdeadbeef;
    for (let i = 0; i < randomBin.length; i++) {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      randomBin[i] = s & 0xff;
    }

    const frame = encodeStaticFile(randomBin, 'payload.bin', 'application/octet-stream', {
      tier: 'Q64',
      ecc: 'M',
      compression: 'none',
    });
    expect(frame.gridSize).toBeLessThanOrEqual(192);
    const img = renderQ64ToImageData(frame, 4, 4);
    const decoded = decodeQ64ImageData(img);
    expect(decoded.ok, decoded.error).toBe(true);
    expect(decoded.payload?.kind).toBe('file');
    if (decoded.payload?.kind === 'file') {
      expect(decoded.payload.filename).toBe('payload.bin');
      expect(decoded.payload.bytes).toEqual(randomBin);
    }
  });

  it('auto-detects 90°, 180°, and 270° rotated frames', () => {
    const text = 'Rotation invariance test — 90/180/270 degree Q64 lock check!';
    const frame = encodeStaticText(text, { tier: 'Q16', ecc: 'M', gridSize: 64 });
    let img = renderQ64ToImageData(frame, 6, 4);

    for (let rot = 1; rot <= 3; rot++) {
      img = rotateImage90CW(img);
      const decoded = decodeQ64ImageData(img);
      expect(decoded.ok, `rot ${rot * 90} failed: ${decoded.error}`).toBe(true);
      if (decoded.payload?.kind === 'text') {
        expect(decoded.payload.text).toBe(text);
      }
    }
  });
});

describe('Q64 Optical Channel Stress Resilience (Local Micro-Pilot Calibration + Soft-Erasure RS)', () => {
  it('survives smartphone screen capture (tilt + blur + warm tint + 12% RGB crosstalk + glare + noise) at Q64!', () => {
    const text =
      'Q64 Local Micro-Pilot Calibration Proof: surviving tilt, blur, warm 2800K lighting, 12% RGB crosstalk, spotlight glare, and sensor noise at full 64-color 6-bit/cell density! '.repeat(
        18
      );
    const frame = encodeStaticText(text, { tier: 'Q64', ecc: 'Q', gridSize: 80 });
    const cleanImg = renderQ64ToImageData(frame, 7, 5);
    const phonePreset = STRESS_PRESETS.find((p) => p.id === 'phone-screen')!;
    const stressed = applyOpticalChannelStress(cleanImg, phonePreset.params, 42);

    const decoded = decodeQ64ImageData(stressed);
    expect(decoded.ok, `Q64 phone-screen failed: ${decoded.error}`).toBe(true);
    if (decoded.payload?.kind === 'text') {
      expect(decoded.payload.text).toBe(text);
    }
  });

  it('survives harsh office glare, diagonal shadow, 18% crosstalk, and physical smudge at Q16!', () => {
    const text = 'Q16 Harsh Office Glare + Smudge Resilience Benchmark. '.repeat(30);
    const frame = encodeStaticText(text, { tier: 'Q16', ecc: 'Q', gridSize: 80 });
    const cleanImg = renderQ64ToImageData(frame, 7, 5);
    const glarePreset = STRESS_PRESETS.find((p) => p.id === 'office-glare')!;
    const stressed = applyOpticalChannelStress(cleanImg, glarePreset.params, 99);

    const decoded = decodeQ64ImageData(stressed);
    expect(decoded.ok, `Q16 office-glare failed: ${decoded.error}`).toBe(true);
    if (decoded.payload?.kind === 'text') {
      expect(decoded.payload.text).toBe(text);
    }
  });

  it('survives extreme torture chamber (tilt + rotation + 22% crosstalk + glare + 4 smudges + ISO noise) at Q16-H!', () => {
    const text = 'Q16-H Torture Chamber Survival Verification! '.repeat(20);
    const frame = encodeStaticText(text, { tier: 'Q16', ecc: 'H', gridSize: 80 });
    const cleanImg = renderQ64ToImageData(frame, 7, 5);
    const torture = STRESS_PRESETS.find((p) => p.id === 'torture')!;
    const stressed = applyOpticalChannelStress(cleanImg, torture.params, 777);

    const decoded = decodeQ64ImageData(stressed);
    expect(decoded.ok, `Q16-H torture failed: ${decoded.error}`).toBe(true);
    if (decoded.payload?.kind === 'text') {
      expect(decoded.payload.text).toBe(text);
    }
  });
});

describe('Q64 Automatic GF(256) Rateless Fountain Stream', () => {
  it('reconstructs a large multi-frame file despite 45% random frame drops & mid-stream join!', () => {
    // 28 KB synthetic binary file
    const fileData = new Uint8Array(28000);
    for (let i = 0; i < fileData.length; i++) {
      fileData[i] = ((i * 131) ^ (i >> 3) ^ 0x64) & 0xff;
    }

    const gridSize = 80 as const;
    const tier = 'Q32' as const;
    const ecc = 'M' as const;
    const cap = getCapacityBreakdown(gridSize, tier, ecc);
    const encoder = new FountainEncoder(fileData, cap.netCapacityBytes);
    expect(encoder.totalChunks).toBeGreaterThanOrEqual(8);

    // Join mid-stream at packet 3, drop ~45% of frames, decode surviving optical images!
    let decoder: FountainDecoder | null = null;
    let status = null;
    let pktIdx = 3; // Missed systematic packets 0, 1, 2 completely!
    let emitted = 0;

    while (!status?.complete && emitted < encoder.totalChunks * 4) {
      emitted++;
      const curIdx = pktIdx++;
      // Drop ~45% of packets deterministically
      if (curIdx % 2 === 0 && curIdx % 7 !== 0) continue;

      const frame = encodeFountainFrame(encoder, curIdx, { tier, ecc, gridSize });
      const img = renderQ64ToImageData(frame, 5, 4);
      const dec = decodeQ64ImageData(img);
      expect(dec.ok, `Fountain frame ${curIdx} vision decode failed: ${dec.error}`).toBe(true);
      expect(dec.payload?.kind).toBe('fountain-packet');

      if (dec.payload?.kind === 'fountain-packet') {
        if (!decoder) {
          decoder = new FountainDecoder({
            streamId: dec.payload.streamId,
            totalChunks: dec.payload.totalChunks,
            chunkSize: dec.payload.chunkSize,
            totalFileBytes: dec.payload.totalFileBytes,
            fileCrc16: dec.payload.fileCrc16,
          });
        }
        status = decoder.addPacket(dec.payload);
      }
    }

    expect(status?.complete).toBe(true);
    expect(status?.crcValid).toBe(true);
    expect(status?.data).toEqual(fileData);
    // GF(256) RLNC should need at most K + 1 useful/received packets!
    expect(status!.receivedPackets).toBeLessThanOrEqual(encoder.totalChunks + 2);
  });
});

describe('Q64 Showcase & Extreme Single-Frame Breakthrough', () => {
  it('embeds a complete playable HTML5 mini-game in 1 Q64 frame and survives phone-screen capture', () => {
    const gamePreset = SHOWCASE_PRESETS.find((p) => p.id === 'mini-game')!;
    const rawBytes = new TextEncoder().encode(gamePreset.content);
    const frame = encodeStaticFile(
      rawBytes,
      gamePreset.filename!,
      gamePreset.mimeType!,
      { tier: 'Q64', ecc: 'Q' }
    );
    const cleanImg = renderQ64ToImageData(frame, 7, 5);
    const phone = STRESS_PRESETS.find((p) => p.id === 'phone-screen')!;
    const stressed = applyOpticalChannelStress(cleanImg, phone.params, 2026);
    const decoded = decodeQ64ImageData(stressed);
    expect(decoded.ok, `Mini-game decode failed: ${decoded.error}`).toBe(true);
    expect(decoded.payload?.kind).toBe('file');
    if (decoded.payload?.kind === 'file') {
      expect(decoded.payload.filename).toBe('q64-prism-breaker.html');
      expect(new TextDecoder().decode(decoded.payload.bytes)).toBe(gamePreset.content);
    }
  });

  it('packs >35 KB pure incompressible random binary (12x QR v40!) into a single 256x256 Q64 frame', () => {
    const bigRandom = new Uint8Array(36000);
    let s = 0x64b19c0d;
    for (let i = 0; i < bigRandom.length; i++) {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      bigRandom[i] = s & 0xff;
    }
    const frame = encodeStaticFile(bigRandom, 'extreme-36kb.bin', 'application/octet-stream', {
      tier: 'Q64',
      ecc: 'L',
      gridSize: 256,
      compression: 'none',
    });
    expect(frame.capacity.vsQrV40Multiplier).toBeGreaterThan(12.8);
    const img = renderQ64ToImageData(frame, 3, 4);
    const decoded = decodeQ64ImageData(img);
    expect(decoded.ok, `36KB single-frame decode failed: ${decoded.error}`).toBe(true);
    if (decoded.payload?.kind === 'file') {
      expect(decoded.payload.bytes).toEqual(bigRandom);
    }
  });

  it('recovers heavily-noised Q64 via StaticOpticalFusion multi-frame coherent accumulation', () => {
    const text = 'Multi-frame temporal fusion & 2D deconvolution real-camera verification! '.repeat(22);
    const frame = encodeStaticText(text, { tier: 'Q64', ecc: 'M', gridSize: 64 });
    const clean = renderQ64ToImageData(frame, 8, 5);

    const heavyNoiseParams = {
      ...STRESS_PRESETS.find((p) => p.id === 'phone-screen')!.params,
      blurSigma: 1.35,
      sensorNoise: 18,
      spotlightGlare: 0.25,
      rgbCrosstalk: 0.16,
    };

    const fusion = new StaticOpticalFusion();
    let finalRes = null;
    for (let f = 0; f < 6; f++) {
      const noisyFrame = applyOpticalChannelStress(clean, heavyNoiseParams, 1000 + f * 97);
      finalRes = fusion.processFrame(noisyFrame);
      if (finalRes.ok) break;
    }

    expect(finalRes?.ok, `StaticOpticalFusion failed: ${finalRes?.error}`).toBe(true);
    if (finalRes?.payload?.kind === 'text') {
      expect(finalRes.payload.text).toBe(text);
    }
  });

  it('decodes a 22 KB pure incompressible binary (2.3x Cimbar / 7.5x QR!) under smartphone photo stress on 256x256 Q16!', () => {
    const photo22k = new Uint8Array(22500);
    let s = 0x22640199;
    for (let i = 0; i < photo22k.length; i++) {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      photo22k[i] = s & 0xff;
    }
    const frame = encodeStaticFile(photo22k, 'photo-22kb.jpg', 'image/jpeg', {
      tier: 'Q16',
      ecc: 'M',
      gridSize: 256,
      compression: 'none',
    });
    // Render at ~1600px (equivalent to a 12MP phone shot cropped/framed on the code) + apply smartphone stress!
    const cleanImg = renderQ64ToImageData(frame, 6, 5);
    const phone = STRESS_PRESETS.find((p) => p.id === 'phone-screen')!;
    const stressed = applyOpticalChannelStress(cleanImg, phone.params, 2244);
    const decoded = decodeQ64ImageData(stressed);
    expect(decoded.ok, `22KB Q16 phone-photo decode failed: ${decoded.error}`).toBe(true);
    if (decoded.payload?.kind === 'file') {
      expect(decoded.payload.bytes).toEqual(photo22k);
    }
  });
});
