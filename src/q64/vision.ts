/**
 * Q64 Pure-TypeScript Computer Vision Pipeline.
 *
 * Works identically on browser ImageData (webcam/upload) AND Node test buffers:
 *  1. Integral-Image Local Adaptive Thresholding (immune to heavy shadows & spotlight glare!)
 *  2. 1:1:3:1:1 Concentric Finder Detection (horizontal + vertical + diagonal cross-check + centroid clustering)
 *  3. Sub-pixel Finder Center Refinement & Convex 4-Corner Quad Ordering
 *  4. Exact 8-DOF Projective Homography (DLT)
 *  5. Auto Grid-Size + 4-Way Rotation Lock via Dual-Redundant RS(32,16) Monochrome Header
 *  6. Core-Weighted Bilinear Cell Sampling (eliminates edge bleed & lens PSF crosstalk)
 */

import type { RawImage } from './encoder';
import {
  decodeHeaderBytes,
  getGridLayout,
  HEADER_ENCODED_BYTES,
  HEADER_H,
  HEADER_W,
  headerMaskBit,
} from './layout';
import {
  VALID_GRID_SIZES,
  type GridSize,
  type Point2D,
  type Q64Header,
  type RGB,
} from './types';

export interface FinderCluster {
  x: number;
  y: number;
  moduleSize: number;
  count: number;
  score: number;
}

/** 3x3 Projective Homography stored as 9 numbers: maps (u, v) -> (x, y) */
export type Homography = Float64Array;

export function applyHomography(H: Homography, u: number, v: number): Point2D {
  const denom = H[6] * u + H[7] * v + H[8];
  const inv = Math.abs(denom) > 1e-12 ? 1 / denom : 1;
  return {
    x: (H[0] * u + H[1] * v + H[2]) * inv,
    y: (H[3] * u + H[4] * v + H[5]) * inv,
  };
}

/** Solves 8x8 linear system A * x = b via Gaussian elimination with partial pivoting */
function solve8x8(A: Float64Array, b: Float64Array): Float64Array | null {
  const M = new Float64Array(8 * 9);
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) M[r * 9 + c] = A[r * 8 + c];
    M[r * 9 + 8] = b[r];
  }

  for (let col = 0; col < 8; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * 9 + col]);
    for (let r = col + 1; r < 8; r++) {
      const v = Math.abs(M[r * 9 + col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      for (let k = col; k < 9; k++) {
        const tmp = M[col * 9 + k];
        M[col * 9 + k] = M[pivotRow * 9 + k];
        M[pivotRow * 9 + k] = tmp;
      }
    }
    const diag = M[col * 9 + col];
    for (let k = col; k < 9; k++) M[col * 9 + k] /= diag;
    for (let r = 0; r < 8; r++) {
      if (r === col) continue;
      const f = M[r * 9 + col];
      for (let k = col; k < 9; k++) M[r * 9 + k] -= f * M[col * 9 + k];
    }
  }

  const out = new Float64Array(8);
  for (let r = 0; r < 8; r++) out[r] = M[r * 9 + 8];
  return out;
}

/** Computes projective homography H mapping 4 source points -> 4 destination points */
export function computeHomography(
  src: [Point2D, Point2D, Point2D, Point2D],
  dst: [Point2D, Point2D, Point2D, Point2D]
): Homography | null {
  const A = new Float64Array(64);
  const b = new Float64Array(8);

  for (let i = 0; i < 4; i++) {
    const { x: u, y: v } = src[i];
    const { x, y } = dst[i];
    const r1 = i * 2;
    const r2 = i * 2 + 1;

    A[r1 * 8 + 0] = u;
    A[r1 * 8 + 1] = v;
    A[r1 * 8 + 2] = 1;
    A[r1 * 8 + 6] = -u * x;
    A[r1 * 8 + 7] = -v * x;
    b[r1] = x;

    A[r2 * 8 + 3] = u;
    A[r2 * 8 + 4] = v;
    A[r2 * 8 + 5] = 1;
    A[r2 * 8 + 6] = -u * y;
    A[r2 * 8 + 7] = -v * y;
    b[r2] = y;
  }

  const sol = solve8x8(A, b);
  if (!sol) return null;
  return new Float64Array([sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6], sol[7], 1]);
}

/** Bilinear RGB sample at floating-point pixel coordinates (x, y) */
export function sampleBilinearRgb(img: RawImage, x: number, y: number): RGB {
  const { data, width, height } = img;
  const cx = Math.max(0, Math.min(width - 1.001, x));
  const cy = Math.max(0, Math.min(height - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(width - 1, x0 + 1);
  const y1 = Math.min(height - 1, y0 + 1);
  const fx = cx - x0;
  const fy = cy - y0;

  const i00 = (y0 * width + x0) * 4;
  const i10 = (y0 * width + x1) * 4;
  const i01 = (y1 * width + x0) * 4;
  const i11 = (y1 * width + x1) * 4;

  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  return {
    r: data[i00] * w00 + data[i10] * w10 + data[i01] * w01 + data[i11] * w11,
    g: data[i00 + 1] * w00 + data[i10 + 1] * w10 + data[i01 + 1] * w01 + data[i11 + 1] * w11,
    b: data[i00 + 2] * w00 + data[i10 + 2] * w10 + data[i01 + 2] * w01 + data[i11 + 2] * w11,
  };
}

/**
 * Core-weighted 5-point cell sampler strictly inside the inner 28% core of a module cell.
 * Minimizes inter-cell lens PSF bleed & LCD moiré while still averaging out ISO sensor noise!
 */
export function createHomographyCellSampler(img: RawImage, H: Homography) {
  const offsets: [number, number, number][] = [
    [0, 0, 0.52],
    [-0.14, 0, 0.12],
    [0.14, 0, 0.12],
    [0, -0.14, 0.12],
    [0, 0.14, 0.12],
  ];

  return (gridRow: number, gridCol: number): RGB => {
    let r = 0;
    let g = 0;
    let b = 0;
    for (let i = 0; i < offsets.length; i++) {
      const [dc, dr, w] = offsets[i];
      const pt = applyHomography(H, gridCol + dc, gridRow + dr);
      const s = sampleBilinearRgb(img, pt.x, pt.y);
      r += s.r * w;
      g += s.g * w;
      b += s.b * w;
    }
    return { r, g, b };
  };
}

/** Builds grayscale array + binary map using fast integral-image adaptive thresholding */
function buildAdaptiveBinary(img: RawImage): { gray: Uint8Array; binary: Uint8Array } {
  const { data, width, height } = img;
  const n = width * height;
  const gray = new Uint8Array(n);
  const integral = new Float64Array((width + 1) * (height + 1));

  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const rowOff = y * width;
    const intRow = (y + 1) * (width + 1);
    const prevIntRow = y * (width + 1);
    for (let x = 0; x < width; x++) {
      const i4 = (rowOff + x) * 4;
      const lum = Math.round(0.2126 * data[i4] + 0.7152 * data[i4 + 1] + 0.0722 * data[i4 + 2]);
      gray[rowOff + x] = lum;
      rowSum += lum;
      integral[intRow + x + 1] = integral[prevIntRow + x + 1] + rowSum;
    }
  }

  // Adaptive window sized ~1/12 of shorter dimension (covers full 7x7 finder comfortably)
  const radius = Math.max(10, Math.min(48, Math.round(Math.min(width, height) / 14)));
  const binary = new Uint8Array(n); // 1 = dark, 0 = light

  for (let y = 0; y < height; y++) {
    const y1 = Math.max(0, y - radius);
    const y2 = Math.min(height - 1, y + radius);
    const r1 = y1 * (width + 1);
    const r2 = (y2 + 1) * (width + 1);
    const rowOff = y * width;

    for (let x = 0; x < width; x++) {
      const x1 = Math.max(0, x - radius);
      const x2 = Math.min(width - 1, x + radius);
      const area = (x2 - x1 + 1) * (y2 - y1 + 1);
      const sum =
        integral[r2 + x2 + 1] -
        integral[r1 + x2 + 1] -
        integral[r2 + x1] +
        integral[r1 + x1];
      const localMean = sum / area;
      // Dark if clearly below local mean (handles glare & shadows cleanly)
      binary[rowOff + x] = gray[rowOff + x] < localMean * 0.88 - 4 ? 1 : 0;
    }
  }

  return { gray, binary };
}

/** Checks whether 5 consecutive run lengths match QR/Q64 1:1:3:1:1 finder ratio */
function matchesFinderRatio(s: [number, number, number, number, number]): boolean {
  const total = s[0] + s[1] + s[2] + s[3] + s[4];
  if (total < 10) return false;
  const mod = total / 7;
  const maxVar = mod * 0.58;
  return (
    Math.abs(s[0] - mod) <= maxVar &&
    Math.abs(s[1] - mod) <= maxVar &&
    Math.abs(s[2] - 3 * mod) <= maxVar * 2.2 &&
    Math.abs(s[3] - mod) <= maxVar &&
    Math.abs(s[4] - mod) <= maxVar
  );
}

/** Cross-checks vertical 1:1:3:1:1 profile centered at (cx, startY), returning refined center Y and moduleSize */
function crossCheckVertical(
  binary: Uint8Array,
  width: number,
  height: number,
  cx: number,
  startY: number,
  estMod: number
): { y: number; mod: number } | null {
  const x = Math.round(cx);
  if (x < 0 || x >= width) return null;
  if (binary[startY * width + x] !== 1) return null;

  const maxRun = Math.ceil(estMod * 5);
  let y = startY;
  const s: [number, number, number, number, number] = [0, 0, 0, 0, 0];

  // Upward from center dark run
  while (y >= 0 && binary[y * width + x] === 1 && s[2] < maxRun) {
    s[2]++;
    y--;
  }
  while (y >= 0 && binary[y * width + x] === 0 && s[1] < maxRun) {
    s[1]++;
    y--;
  }
  while (y >= 0 && binary[y * width + x] === 1 && s[0] < maxRun) {
    s[0]++;
    y--;
  }
  if (s[0] === 0 || s[1] === 0) return null;

  // Downward from center dark run
  y = startY + 1;
  while (y < height && binary[y * width + x] === 1 && s[2] < maxRun * 2) {
    s[2]++;
    y++;
  }
  while (y < height && binary[y * width + x] === 0 && s[3] < maxRun) {
    s[3]++;
    y++;
  }
  while (y < height && binary[y * width + x] === 1 && s[4] < maxRun) {
    s[4]++;
    y++;
  }
  if (s[3] === 0 || s[4] === 0) return null;

  if (!matchesFinderRatio(s)) return null;
  const total = s[0] + s[1] + s[2] + s[3] + s[4];
  const centerY = y - s[4] - s[3] - s[2] * 0.5;
  return { y: centerY, mod: total / 7 };
}

/** Cross-checks diagonal 1:1:3:1:1 profile centered at (cx, cy) to eliminate false stripes */
function crossCheckDiagonal(
  binary: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  estMod: number
): boolean {
  const ix = Math.round(cx);
  const iy = Math.round(cy);
  if (ix < 0 || ix >= width || iy < 0 || iy >= height) return false;
  if (binary[iy * width + ix] !== 1) return false;

  const maxStep = Math.ceil(estMod * 6);
  const s: [number, number, number, number, number] = [0, 0, 0, 0, 0];

  let d = 0;
  while (ix - d >= 0 && iy - d >= 0 && binary[(iy - d) * width + (ix - d)] === 1 && d < maxStep) {
    s[2]++;
    d++;
  }
  while (ix - d >= 0 && iy - d >= 0 && binary[(iy - d) * width + (ix - d)] === 0 && d < maxStep) {
    s[1]++;
    d++;
  }
  while (ix - d >= 0 && iy - d >= 0 && binary[(iy - d) * width + (ix - d)] === 1 && d < maxStep) {
    s[0]++;
    d++;
  }

  d = 1;
  while (
    ix + d < width &&
    iy + d < height &&
    binary[(iy + d) * width + (ix + d)] === 1 &&
    d < maxStep
  ) {
    s[2]++;
    d++;
  }
  while (
    ix + d < width &&
    iy + d < height &&
    binary[(iy + d) * width + (ix + d)] === 0 &&
    d < maxStep
  ) {
    s[3]++;
    d++;
  }
  while (
    ix + d < width &&
    iy + d < height &&
    binary[(iy + d) * width + (ix + d)] === 1 &&
    d < maxStep
  ) {
    s[4]++;
    d++;
  }

  const total = s[0] + s[1] + s[2] + s[3] + s[4];
  if (total < 10) return false;
  const mod = total / 7;
  const maxVar = mod * 0.72;
  return (
    s[0] > 0 &&
    s[1] > 0 &&
    s[3] > 0 &&
    s[4] > 0 &&
    Math.abs(s[0] - mod) <= maxVar &&
    Math.abs(s[1] - mod) <= maxVar &&
    Math.abs(s[2] - 3 * mod) <= maxVar * 2.5 &&
    Math.abs(s[3] - mod) <= maxVar &&
    Math.abs(s[4] - mod) <= maxVar
  );
}

/** Sub-pixel dark-core centroid refinement inside the 3x3 finder core */
function refineFinderCenter(
  gray: Uint8Array,
  width: number,
  height: number,
  cx: number,
  cy: number,
  mod: number
): Point2D {
  const rad = Math.max(2, Math.round(mod * 2.2));
  const x0 = Math.max(0, Math.round(cx) - rad);
  const x1 = Math.min(width - 1, Math.round(cx) + rad);
  const y0 = Math.max(0, Math.round(cy) - rad);
  const y1 = Math.min(height - 1, Math.round(cy) + rad);

  let minG = 255;
  let maxG = 0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const v = gray[y * width + x];
      if (v < minG) minG = v;
      if (v > maxG) maxG = v;
    }
  }
  const thresh = minG + (maxG - minG) * 0.48;

  // Inner core radius ~1.6 * mod
  const coreRad = Math.max(1.5, mod * 1.65);
  let sumW = 0;
  let sumX = 0;
  let sumY = 0;

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy > coreRad * coreRad) continue;
      const v = gray[y * width + x];
      if (v <= thresh) {
        const w = thresh - v + 1;
        sumW += w;
        sumX += (x + 0.5) * w;
        sumY += (y + 0.5) * w;
      }
    }
  }

  if (sumW <= 0) return { x: cx, y: cy };
  return { x: sumX / sumW, y: sumY / sumW };
}

/** Orders 4 points clockwise starting from top-left-most point */
function orderQuadClockwise(pts: [Point2D, Point2D, Point2D, Point2D]): [Point2D, Point2D, Point2D, Point2D] {
  const cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) / 4;
  const cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) / 4;
  const sorted = [...pts].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
  );
  // Rotate so index 0 is the corner closest to top-left (min x + y)
  let bestStart = 0;
  let bestScore = Infinity;
  for (let i = 0; i < 4; i++) {
    const s = sorted[i].x + sorted[i].y;
    if (s < bestScore) {
      bestScore = s;
      bestStart = i;
    }
  }
  return [
    sorted[bestStart],
    sorted[(bestStart + 1) % 4],
    sorted[(bestStart + 2) % 4],
    sorted[(bestStart + 3) % 4],
  ];
}

function dist(a: Point2D, b: Point2D): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/** Detects 4 corner finder patterns and returns ordered candidate quads */
export function detectFinderQuads(
  img: RawImage
): { corners: [Point2D, Point2D, Point2D, Point2D]; avgModuleSize: number }[] {
  const { width, height } = img;
  const { gray, binary } = buildAdaptiveBinary(img);

  const clusters: FinderCluster[] = [];
  const stepY = height > 640 ? 2 : 1;

  for (let y = 2; y < height - 2; y += stepY) {
    const rowOff = y * width;
    let state = 0; // 0:D, 1:L, 2:D(3), 3:L, 4:D
    const counts: [number, number, number, number, number] = [0, 0, 0, 0, 0];

    for (let x = 0; x < width; x++) {
      const isDark = binary[rowOff + x] === 1;
      if (isDark) {
        if (state % 2 === 1) state++;
        counts[state]++;
      } else {
        if (state % 2 === 0) {
          if (state === 4) {
            if (matchesFinderRatio(counts)) {
              const total = counts[0] + counts[1] + counts[2] + counts[3] + counts[4];
              const estMod = total / 7;
              const cx = x - counts[4] - counts[3] - counts[2] * 0.5;
              const vCheck = crossCheckVertical(binary, width, height, cx, y, estMod);
              if (vCheck && crossCheckDiagonal(binary, width, height, cx, vCheck.y, estMod)) {
                const mod = (estMod + vCheck.mod) * 0.5;
                // Merge into existing cluster or add new
                let merged = false;
                for (let k = 0; k < clusters.length; k++) {
                  const cl = clusters[k];
                  const tol = Math.max(mod, cl.moduleSize) * 3.0;
                  if (
                    Math.abs(cl.x - cx) <= tol &&
                    Math.abs(cl.y - vCheck.y) <= tol &&
                    Math.abs(cl.moduleSize - mod) <= Math.max(2.0, mod * 0.6)
                  ) {
                    const n = cl.count + 1;
                    cl.x = (cl.x * cl.count + cx) / n;
                    cl.y = (cl.y * cl.count + vCheck.y) / n;
                    cl.moduleSize = (cl.moduleSize * cl.count + mod) / n;
                    cl.count = n;
                    merged = true;
                    break;
                  }
                }
                if (!merged) {
                  clusters.push({ x: cx, y: vCheck.y, moduleSize: mod, count: 1, score: 0 });
                }
              }
            }
            // Shift run counts by 2
            counts[0] = counts[2];
            counts[1] = counts[3];
            counts[2] = counts[4];
            counts[3] = 1;
            counts[4] = 0;
            state = 3;
          } else {
            state++;
            counts[state]++;
          }
        } else {
          counts[state]++;
        }
      }
    }
  }

  // Score and select top clusters
  for (const cl of clusters) {
    cl.score = cl.count * Math.sqrt(cl.moduleSize);
  }
  clusters.sort((a, b) => b.score - a.score);
  const top = clusters.slice(0, 12);

  if (top.length < 4) return [];

  // Score all 4-combinations for convex square-like projection geometry
  const candidates: {
    corners: [Point2D, Point2D, Point2D, Point2D];
    avgModuleSize: number;
    quadScore: number;
  }[] = [];

  for (let a = 0; a < top.length; a++) {
    for (let b = a + 1; b < top.length; b++) {
      for (let c = b + 1; c < top.length; c++) {
        for (let d = c + 1; d < top.length; d++) {
          const group = [top[a], top[b], top[c], top[d]];
          const mods = group.map((g) => g.moduleSize);
          const minMod = Math.min(...mods);
          const maxMod = Math.max(...mods);
          // Even under strong perspective tilt, corner module sizes stay within 2.4x ratio
          if (maxMod > minMod * 2.4) continue;

          const ordered = orderQuadClockwise([
            { x: group[0].x, y: group[0].y },
            { x: group[1].x, y: group[1].y },
            { x: group[2].x, y: group[2].y },
            { x: group[3].x, y: group[3].y },
          ]);

          const s0 = dist(ordered[0], ordered[1]);
          const s1 = dist(ordered[1], ordered[2]);
          const s2 = dist(ordered[2], ordered[3]);
          const s3 = dist(ordered[3], ordered[0]);
          const minS = Math.min(s0, s1, s2, s3);
          const maxS = Math.max(s0, s1, s2, s3);
          if (minS < minMod * 28 || maxS > minS * 2.2) continue;

          // Check diagonals are roughly similar and longer than sides (convex quad)
          const d0 = dist(ordered[0], ordered[2]);
          const d1 = dist(ordered[1], ordered[3]);
          if (Math.min(d0, d1) < minS * 1.05 || Math.max(d0, d1) > Math.min(d0, d1) * 1.9) {
            continue;
          }

          // Cross product sign check for strict convexity
          let convex = true;
          for (let k = 0; k < 4; k++) {
            const p0 = ordered[k];
            const p1 = ordered[(k + 1) % 4];
            const p2 = ordered[(k + 2) % 4];
            const cross = (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
            if (cross <= 0) {
              convex = false;
              break;
            }
          }
          if (!convex) continue;

          const hitScore = group.reduce((acc, g) => acc + g.score, 0);
          const aspectPenalty = maxS / minS;
          const areaScore = Math.sqrt(d0 * d1);
          const quadScore = (hitScore * areaScore) / (aspectPenalty * aspectPenalty);

          candidates.push({
            corners: ordered,
            avgModuleSize: mods.reduce((acc, m) => acc + m, 0) / 4,
            quadScore,
          });
        }
      }
    }
  }

  candidates.sort((a, b) => b.quadScore - a.quadScore);

  // Sub-pixel refine top 4 candidate quads
  return candidates.slice(0, 4).map((cand) => {
    const refined: [Point2D, Point2D, Point2D, Point2D] = [
      refineFinderCenter(gray, width, height, cand.corners[0].x, cand.corners[0].y, cand.avgModuleSize),
      refineFinderCenter(gray, width, height, cand.corners[1].x, cand.corners[1].y, cand.avgModuleSize),
      refineFinderCenter(gray, width, height, cand.corners[2].x, cand.corners[2].y, cand.avgModuleSize),
      refineFinderCenter(gray, width, height, cand.corners[3].x, cand.corners[3].y, cand.avgModuleSize),
    ];
    return { corners: refined, avgModuleSize: cand.avgModuleSize };
  });
}

function luma(rgb: RGB): number {
  return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

/**
 * Samples the 32x8 monochrome header at either primary (top) or mirror (bottom) location
 * using local adaptive luminance thresholding (works even under glare/shadow gradients).
 */
function sampleAndDecodeHeader(
  img: RawImage,
  H: Homography,
  gridSize: GridSize,
  mirror: boolean
): { ok: true; header: Q64Header; errorsCorrected: number } | { ok: false } {
  const layout = getGridLayout(gridSize);
  const sampler = createHomographyCellSampler(img, H);
  const startRow = mirror ? gridSize - HEADER_H : 0;
  const startCol = layout.headerStartCol;

  // Sample all 256 luminances
  const lums = new Float32Array(256);
  for (let dr = 0; dr < HEADER_H; dr++) {
    for (let dc = 0; dc < HEADER_W; dc++) {
      const rgb = sampler(startRow + dr + 0.5, startCol + dc + 0.5);
      lums[dr * HEADER_W + dc] = luma(rgb);
    }
  }

  // Local column-window threshold (radius 4 cols) so glare/shadow gradients across the header don't break bits!
  const bytes = new Uint8Array(HEADER_ENCODED_BYTES);
  for (let dr = 0; dr < HEADER_H; dr++) {
    for (let dc = 0; dc < HEADER_W; dc++) {
      let minL = 255;
      let maxL = 0;
      const c0 = Math.max(0, dc - 4);
      const c1 = Math.min(HEADER_W - 1, dc + 4);
      for (let rr = 0; rr < HEADER_H; rr++) {
        for (let cc = c0; cc <= c1; cc++) {
          const v = lums[rr * HEADER_W + cc];
          if (v < minL) minL = v;
          if (v > maxL) maxL = v;
        }
      }
      const thresh = (minL + maxL) * 0.5;
      const bitIdx = dr * HEADER_W + dc;
      const rawBit = lums[bitIdx] > thresh ? 1 : 0;
      const unmaskedBit = rawBit ^ headerMaskBit(dr, dc);
      if (unmaskedBit) {
        bytes[bitIdx >> 3] |= 1 << (7 - (bitIdx & 7));
      }
    }
  }

  const decoded = decodeHeaderBytes(bytes);
  if (!decoded.ok || decoded.header.gridSize !== gridSize) {
    return { ok: false };
  }
  return decoded;
}

export interface LockedGeometry {
  header: Q64Header;
  homography: Homography;
  corners: [Point2D, Point2D, Point2D, Point2D];
  rotationDeg: 0 | 90 | 180 | 270;
  headerSource: 'primary' | 'mirror';
  headerErrorsCorrected: number;
}

/** Fast bilinear downscale solely for rapid finder-pattern localization on 1080p/4K camera frames */
function downscaleForFinderScan(img: RawImage, maxDim: number): { small: RawImage; scaleX: number; scaleY: number } {
  const { width, height, data } = img;
  const longest = Math.max(width, height);
  if (longest <= maxDim) {
    return { small: img, scaleX: 1, scaleY: 1 };
  }
  const ratio = maxDim / longest;
  const sw = Math.max(120, Math.round(width * ratio));
  const sh = Math.max(120, Math.round(height * ratio));
  const out = new Uint8ClampedArray(sw * sh * 4);
  const scaleX = width / sw;
  const scaleY = height / sh;

  for (let y = 0; y < sh; y++) {
    const sy = Math.min(height - 1, Math.floor((y + 0.5) * scaleY));
    const srcRow = sy * width;
    const dstRow = y * sw;
    for (let x = 0; x < sw; x++) {
      const sx = Math.min(width - 1, Math.floor((x + 0.5) * scaleX));
      const si = (srcRow + sx) * 4;
      const di = (dstRow + x) * 4;
      out[di] = data[si];
      out[di + 1] = data[si + 1];
      out[di + 2] = data[si + 2];
      out[di + 3] = 255;
    }
  }
  return { small: { data: out, width: sw, height: sh }, scaleX, scaleY };
}

/** Sub-pixel dark-core refinement directly on full-resolution RGBA image around a scaled candidate point */
function refineFinderOnFullRes(img: RawImage, cx: number, cy: number, mod: number): Point2D {
  const { width, height, data } = img;
  const rad = Math.max(3, Math.round(mod * 2.2));
  const x0 = Math.max(0, Math.round(cx) - rad);
  const x1 = Math.min(width - 1, Math.round(cx) + rad);
  const y0 = Math.max(0, Math.round(cy) - rad);
  const y1 = Math.min(height - 1, Math.round(cy) + rad);

  let minG = 255;
  let maxG = 0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i4 = (y * width + x) * 4;
      const v = 0.2126 * data[i4] + 0.7152 * data[i4 + 1] + 0.0722 * data[i4 + 2];
      if (v < minG) minG = v;
      if (v > maxG) maxG = v;
    }
  }
  const thresh = minG + (maxG - minG) * 0.46;
  const coreRad = Math.max(2, mod * 1.65);
  let sumW = 0;
  let sumX = 0;
  let sumY = 0;

  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy > coreRad * coreRad) continue;
      const i4 = (y * width + x) * 4;
      const v = 0.2126 * data[i4] + 0.7152 * data[i4 + 1] + 0.0722 * data[i4 + 2];
      if (v <= thresh) {
        const w = thresh - v + 1;
        sumW += w;
        sumX += (x + 0.5) * w;
        sumY += (y + 0.5) * w;
      }
    }
  }
  if (sumW <= 0) return { x: cx, y: cy };
  return { x: sumX / sumW, y: sumY / sumW };
}

/**
 * Locks exact homography, rotation (0/90/180/270), and gridSize by verifying the RS-protected Q64 header.
 * Adaptive multi-scale detection:
 *  - Pass A: Fast finder scan at 720px (~10ms for live 1080p video & 48x48..160x160 codes)
 *  - Pass B: High-res finder scan at 1440px (automatically unlocks ultra-dense 192x192..256x256 22KB-42KB codes on 12MP photos!)
 *  - Both passes re-project & sub-pixel refine corners onto FULL NATIVE resolution (up to 4000px!) for zero downscale blur.
 */
export function lockQ64Geometry(img: RawImage): LockedGeometry | null {
  const longest = Math.max(img.width, img.height);
  const scanDims = longest > 1100 ? [720, 1440] : [720];

  for (const scanDim of scanDims) {
    const { small, scaleX, scaleY } = downscaleForFinderScan(img, scanDim);
    const rawQuads = detectFinderQuads(small);
    if (rawQuads.length === 0) continue;

    const avgScale = (scaleX + scaleY) * 0.5;
    const quads =
      avgScale === 1
        ? rawQuads
        : rawQuads.map((q) => {
            const fullMod = q.avgModuleSize * avgScale;
            const scaled: [Point2D, Point2D, Point2D, Point2D] = [
              refineFinderOnFullRes(img, q.corners[0].x * scaleX, q.corners[0].y * scaleY, fullMod),
              refineFinderOnFullRes(img, q.corners[1].x * scaleX, q.corners[1].y * scaleY, fullMod),
              refineFinderOnFullRes(img, q.corners[2].x * scaleX, q.corners[2].y * scaleY, fullMod),
              refineFinderOnFullRes(img, q.corners[3].x * scaleX, q.corners[3].y * scaleY, fullMod),
            ];
            return { corners: scaled, avgModuleSize: fullMod };
          });

    for (const quad of quads) {
      const [p0, p1, p2, p3] = quad.corners;
      const avgSide = (dist(p0, p1) + dist(p1, p2) + dist(p2, p3) + dist(p3, p0)) / 4;
      const estN = avgSide / Math.max(1, quad.avgModuleSize) + 7;

      const orderedSizes = [...VALID_GRID_SIZES].sort(
        (a, b) => Math.abs(a - estN) - Math.abs(b - estN)
      );

      for (const N of orderedSizes) {
        const canonical: [Point2D, Point2D, Point2D, Point2D] = [
          { x: 3.5, y: 3.5 },
          { x: N - 3.5, y: 3.5 },
          { x: N - 3.5, y: N - 3.5 },
          { x: 3.5, y: N - 3.5 },
        ];

        for (let rot = 0; rot < 4; rot++) {
          const rotatedCorners: [Point2D, Point2D, Point2D, Point2D] = [
            quad.corners[rot % 4],
            quad.corners[(rot + 1) % 4],
            quad.corners[(rot + 2) % 4],
            quad.corners[(rot + 3) % 4],
          ];
          const H = computeHomography(canonical, rotatedCorners);
          if (!H) continue;

          const prim = sampleAndDecodeHeader(img, H, N, false);
          if (prim.ok) {
            return {
              header: prim.header,
              homography: H,
              corners: rotatedCorners,
              rotationDeg: ((rot * 90) % 360) as 0 | 90 | 180 | 270,
              headerSource: 'primary',
              headerErrorsCorrected: prim.errorsCorrected,
            };
          }

          const mir = sampleAndDecodeHeader(img, H, N, true);
          if (mir.ok) {
            return {
              header: mir.header,
              homography: H,
              corners: rotatedCorners,
              rotationDeg: ((rot * 90) % 360) as 0 | 90 | 180 | 270,
              headerSource: 'mirror',
              headerErrorsCorrected: mir.errorsCorrected,
            };
          }
        }
      }
    }
  }

  return null;
}
