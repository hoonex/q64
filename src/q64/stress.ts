/**
 * Q64 Optical Channel Stress Simulator.
 *
 * Applies realistic camera, display, lighting, and physical degradations directly to RGBA buffers:
 *  - 3D perspective tilt + in-plane rotation (projective warp with clean canvas padding)
 *  - Separable Gaussian lens defocus blur
 *  - Ambient lighting color temperature shift (2800K warm <-> 9000K cool)
 *  - Camera Bayer RGB channel crosstalk matrix
 *  - Display/camera gamma mismatch
 *  - Radial specular spotlight glare + directional shadow gradient
 *  - Gaussian ISO sensor noise
 *  - Random circular physical smudges / occlusions
 */

import type { RawImage } from './encoder';
import { linearToSrgb, srgbToLinear } from './oklab';
import type { ChannelStressParams, Point2D } from './types';
import { applyHomography, computeHomography, sampleBilinearRgb } from './vision';

export interface StressPreset {
  id: string;
  name: string;
  description: string;
  params: ChannelStressParams;
}

export const STRESS_PRESETS: StressPreset[] = [
  {
    id: 'clean',
    name: '클린 디지털',
    description: '무손실 화면 캡처 / PNG 공유',
    params: {
      blurSigma: 0,
      perspectiveTilt: 0,
      rotationDeg: 0,
      colorTempShift: 0,
      rgbCrosstalk: 0,
      spotlightGlare: 0,
      shadowGradient: 0,
      sensorNoise: 0,
      gammaShift: 1.0,
      smudgeCount: 0,
      smudgeRadius: 0.04,
    },
  },
  {
    id: 'phone-screen',
    name: '스마트폰 화면 촬영',
    description: '약한 기울기 + 실내 난색 조명 + 12% 색혼선 + ISO 노이즈',
    params: {
      blurSigma: 0.7,
      perspectiveTilt: 0.08,
      rotationDeg: 6,
      colorTempShift: -0.35,
      rgbCrosstalk: 0.12,
      spotlightGlare: 0.18,
      shadowGradient: 0.15,
      sensorNoise: 6,
      gammaShift: 1.15,
      smudgeCount: 0,
      smudgeRadius: 0.04,
    },
  },
  {
    id: 'office-glare',
    name: '형광등 반사광 & 그림자',
    description: '강한 스포트라이트 반사 + 대각선 그림자 + 18% RGB 크로스토크',
    params: {
      blurSigma: 0.9,
      perspectiveTilt: 0.11,
      rotationDeg: -10,
      colorTempShift: 0.45,
      rgbCrosstalk: 0.18,
      spotlightGlare: 0.42,
      shadowGradient: 0.32,
      sensorNoise: 8,
      gammaShift: 1.25,
      smudgeCount: 1,
      smudgeRadius: 0.045,
    },
  },
  {
    id: 'damaged-print',
    name: '얼룩·훼손 인쇄물',
    description: '물리적 얼룩 3개 + 감마 왜곡 + 따뜻한 실내등 + 블러',
    params: {
      blurSigma: 1.0,
      perspectiveTilt: 0.09,
      rotationDeg: 14,
      colorTempShift: -0.5,
      rgbCrosstalk: 0.16,
      spotlightGlare: 0.15,
      shadowGradient: 0.25,
      sensorNoise: 9,
      gammaShift: 1.32,
      smudgeCount: 3,
      smudgeRadius: 0.05,
    },
  },
  {
    id: 'torture',
    name: '극한 광학 테스트',
    description: '큰 기울기·회전 + 반사광 + 22% 크로스토크 + 얼룩 4개 + 고노이즈',
    params: {
      blurSigma: 1.1,
      perspectiveTilt: 0.14,
      rotationDeg: -18,
      colorTempShift: -0.55,
      rgbCrosstalk: 0.22,
      spotlightGlare: 0.48,
      shadowGradient: 0.35,
      sensorNoise: 12,
      gammaShift: 1.35,
      smudgeCount: 4,
      smudgeRadius: 0.045,
    },
  },
];

function makeRng(seed: number) {
  let s = seed >>> 0 || 0x13579bdf;
  return () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return (s >>> 0) / 4294967296;
  };
}

/** Separable Gaussian blur on RGBA image */
function applyGaussianBlur(img: RawImage, sigma: number): RawImage {
  if (sigma <= 0.15) return img;
  const { width, height, data } = img;
  const radius = Math.min(8, Math.max(1, Math.ceil(sigma * 2.4)));
  const kernel = new Float32Array(radius * 2 + 1);
  let kSum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = v;
    kSum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(width * height * 3);
  // Horizontal pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.max(0, Math.min(width - 1, x + k));
        const idx = (y * width + sx) * 4;
        const w = kernel[k + radius];
        r += data[idx] * w;
        g += data[idx + 1] * w;
        b += data[idx + 2] * w;
      }
      const o = (y * width + x) * 3;
      tmp[o] = r;
      tmp[o + 1] = g;
      tmp[o + 2] = b;
    }
  }

  // Vertical pass
  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.max(0, Math.min(height - 1, y + k));
        const idx = (sy * width + x) * 3;
        const w = kernel[k + radius];
        r += tmp[idx] * w;
        g += tmp[idx + 1] * w;
        b += tmp[idx + 2] * w;
      }
      const o = (y * width + x) * 4;
      out[o] = Math.round(r);
      out[o + 1] = Math.round(g);
      out[o + 2] = Math.round(b);
      out[o + 3] = 255;
    }
  }
  return { data: out, width, height };
}

/** Applies 3D perspective tilt + in-plane rotation while keeping the entire code cleanly framed */
function applyPerspectiveAndRotation(
  img: RawImage,
  tilt: number,
  rotationDeg: number
): RawImage {
  if (Math.abs(tilt) < 1e-4 && Math.abs(rotationDeg) < 0.05) return img;
  const { width, height } = img;
  const cx = width * 0.5;
  const cy = height * 0.5;
  const rad = (rotationDeg * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);

  // Shrink slightly so rotated + tilted corners remain comfortably inside viewport
  const scale = 1 / (1 + Math.abs(Math.sin(rad)) * 0.34 + Math.abs(tilt) * 0.75);
  const hw = width * 0.5 * scale;
  const hh = height * 0.5 * scale;

  // Perspective foreshortening on top edge vs bottom edge
  const topScale = 1 - tilt * 0.65;
  const botScale = 1 + tilt * 0.35;

  const rawDst: [Point2D, Point2D, Point2D, Point2D] = [
    { x: -hw * topScale, y: -hh * (1 - Math.abs(tilt) * 0.25) },
    { x: hw * topScale, y: -hh * (1 - Math.abs(tilt) * 0.25) },
    { x: hw * botScale, y: hh },
    { x: -hw * botScale, y: hh },
  ];

  const dstCorners: [Point2D, Point2D, Point2D, Point2D] = rawDst.map((p) => ({
    x: cx + p.x * cos - p.y * sin,
    y: cy + p.x * sin + p.y * cos,
  })) as [Point2D, Point2D, Point2D, Point2D];

  const srcCorners: [Point2D, Point2D, Point2D, Point2D] = [
    { x: 0, y: 0 },
    { x: width - 1, y: 0 },
    { x: width - 1, y: height - 1 },
    { x: 0, y: height - 1 },
  ];

  // Inverse homography: maps output pixel (x, y) -> source pixel (u, v)
  const invH = computeHomography(dstCorners, srcCorners);
  if (!invH) return img;

  const out = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = applyHomography(invH, x, y);
      const o = (y * width + x) * 4;
      if (p.x >= 0 && p.x < width - 1 && p.y >= 0 && p.y < height - 1) {
        const rgb = sampleBilinearRgb(img, p.x, p.y);
        out[o] = Math.round(rgb.r);
        out[o + 1] = Math.round(rgb.g);
        out[o + 2] = Math.round(rgb.b);
        out[o + 3] = 255;
      } else {
        // Subtle neutral desk/backdrop outside frame
        out[o] = 228;
        out[o + 1] = 230;
        out[o + 2] = 234;
        out[o + 3] = 255;
      }
    }
  }
  return { data: out, width, height };
}

/**
 * Runs the complete optical channel degradation chain on a rendered Q64 image.
 */
export function applyOpticalChannelStress(
  source: RawImage,
  params: ChannelStressParams,
  seed = 2026064
): RawImage {
  const rng = makeRng(seed);
  // 1. Physical smudges placed in code coordinates before blur/perspective
  const { width, height } = source;
  const workingData = new Uint8ClampedArray(source.data);

  if (params.smudgeCount > 0) {
    for (let s = 0; s < params.smudgeCount; s++) {
      // Keep smudges away from the 4 extreme corners so finders remain lockable
      const sx = width * (0.22 + rng() * 0.56);
      const sy = height * (0.22 + rng() * 0.56);
      const rad = width * params.smudgeRadius * (0.75 + rng() * 0.5);
      const radSq = rad * rad;
      const tone = 35 + rng() * 140; // Dark thumb/ink or dusty gray blotch
      const y0 = Math.max(0, Math.floor(sy - rad));
      const y1 = Math.min(height - 1, Math.ceil(sy + rad));
      const x0 = Math.max(0, Math.floor(sx - rad));
      const x1 = Math.min(width - 1, Math.ceil(sx + rad));
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          const d2 = (x - sx) * (x - sx) + (y - sy) * (y - sy);
          if (d2 <= radSq) {
            const alpha = Math.min(1, (1 - Math.sqrt(d2) / rad) * 1.8);
            const idx = (y * width + x) * 4;
            workingData[idx] = Math.round(workingData[idx] * (1 - alpha) + tone * alpha);
            workingData[idx + 1] = Math.round(workingData[idx + 1] * (1 - alpha) + tone * 0.96 * alpha);
            workingData[idx + 2] = Math.round(workingData[idx + 2] * (1 - alpha) + tone * 0.92 * alpha);
          }
        }
      }
    }
  }

  let cur: RawImage = { data: workingData, width, height };

  // 2. Geometric warp (3D perspective tilt + rotation)
  cur = applyPerspectiveAndRotation(cur, params.perspectiveTilt, params.rotationDeg);

  // 3. Lens PSF Gaussian Blur
  cur = applyGaussianBlur(cur, params.blurSigma);

  // 4. Photometric channel: RGB Crosstalk + Color Temp + Shadow Gradient + Spotlight Glare + Gamma + ISO Noise
  const ct = params.colorTempShift; // -1 warm (more R/G, less B) .. +1 cool (more B, less R)
  const gainR = ct < 0 ? 1.0 + -ct * 0.16 : 1.0 - ct * 0.24;
  const gainG = 1.0 - Math.abs(ct) * 0.04;
  const gainB = ct > 0 ? 1.0 + ct * 0.18 : 1.0 - -ct * 0.34;

  const xt = params.rgbCrosstalk; // 0..0.35 cross-channel leakage
  const diag = 1 - xt;
  const off = xt * 0.5;

  const glareCx = width * 0.32;
  const glareCy = height * 0.34;
  const glareSigmaSq = Math.pow(width * 0.26, 2);

  const out = new Uint8ClampedArray(cur.data.length);
  const invGamma = 1 / Math.max(0.5, Math.min(2.0, params.gammaShift));

  for (let y = 0; y < height; y++) {
    const yn = y / height;
    for (let x = 0; x < width; x++) {
      const xn = x / width;
      const idx = (y * width + x) * 4;

      // Linearize
      let r = srgbToLinear(cur.data[idx]);
      let g = srgbToLinear(cur.data[idx + 1]);
      let b = srgbToLinear(cur.data[idx + 2]);

      // Camera Bayer RGB Crosstalk Matrix
      const cr = r * diag + g * off + b * off;
      const cg = r * off + g * diag + b * off;
      const cb = r * off + g * off + b * diag;

      // Directional shadow gradient (top-left bright -> bottom-right shadowed)
      const shadow = 1 - params.shadowGradient * (0.55 * xn + 0.45 * yn);

      // Ambient color temperature + shadow attenuation
      r = cr * gainR * shadow;
      g = cg * gainG * shadow;
      b = cb * gainB * shadow;

      // Radial specular spotlight glare (adds bright white lift locally!)
      if (params.spotlightGlare > 0) {
        const dx = x - glareCx;
        const dy = y - glareCy;
        const glare = params.spotlightGlare * Math.exp(-(dx * dx + dy * dy) / (2 * glareSigmaSq));
        r += glare * 0.85;
        g += glare * 0.84;
        b += glare * 0.82;
      }

      // Convert back to sRGB + apply gamma mismatch
      let sr = linearToSrgb(r);
      let sg = linearToSrgb(g);
      let sb = linearToSrgb(b);

      if (Math.abs(params.gammaShift - 1.0) > 0.01) {
        sr = Math.round(Math.pow(sr / 255, invGamma) * 255);
        sg = Math.round(Math.pow(sg / 255, invGamma) * 255);
        sb = Math.round(Math.pow(sb / 255, invGamma) * 255);
      }

      // Gaussian ISO sensor noise (Box-Muller approximation using sum of 3 uniforms)
      if (params.sensorNoise > 0) {
        const n1 = (rng() + rng() + rng() - 1.5) * 1.63 * params.sensorNoise;
        const n2 = (rng() + rng() + rng() - 1.5) * 1.63 * params.sensorNoise;
        const n3 = (rng() + rng() + rng() - 1.5) * 1.63 * params.sensorNoise;
        sr += n1;
        sg += n2;
        sb += n3;
      }

      out[idx] = Math.max(0, Math.min(255, Math.round(sr)));
      out[idx + 1] = Math.max(0, Math.min(255, Math.round(sg)));
      out[idx + 2] = Math.max(0, Math.min(255, Math.round(sb)));
      out[idx + 3] = 255;
    }
  }

  return { data: out, width, height };
}
