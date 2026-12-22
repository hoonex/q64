/**
 * Q64 Distributed Local Micro-Pilot Color Calibration & Sub-Pixel Micro-Mesh Engine.
 *
 * Solves the #1 failure mode of every previous color barcode (HCCB, HCC2D, JAB, Cimbar):
 *  - Uneven spotlight glare & shadow gradients
 *  - Ambient lighting color temperature (2800K warm -> 9000K cool)
 *  - Camera Bayer RGB channel crosstalk
 *  - Display/camera gamma nonlinearity
 *  - Local lens barrel distortion / surface curvature
 *
 * Each 2x3 micro-pilot contains [Black, White, MidGray, Red, Green, Blue].
 * At decode time, every healthy patch solves a local gamma + 3x4 ridge-regularized inverse affine color matrix,
 * rejecting occluded/smudged patches automatically and smoothly interpolating across the entire grid via Shepard IDW!
 */

import type { GridLayout, PilotPatchSpec } from './layout';
import {
  linearRgbToOklab,
  linearToSrgb,
  PILOT_ANCHOR_LINEAR,
  srgbToLinear,
} from './oklab';
import type { Oklab, PilotCalibrationSample, RGB } from './types';

export type CellSampler = (gridRow: number, gridCol: number) => RGB;

export interface LocalColorTransform {
  pilot: PilotPatchSpec;
  gamma: [number, number, number];
  /** 4x3 inverse color matrix W mapping [obsLinR, obsLinG, obsLinB, 1] -> [trueLinR, trueLinG, trueLinB] */
  matrix4x3: Float64Array; // length 12: row-major 4 rows x 3 cols
  shiftX: number;
  shiftY: number;
  healthy: boolean;
  contrast: number;
  residual: number;
  observedRgb: RGB[];
  calibratedRgb: RGB[];
}

export interface CalibrationField {
  patches: LocalColorTransform[];
  healthyPatches: LocalColorTransform[];
  globalFallback: LocalColorTransform;
  samples: PilotCalibrationSample[];
}

function luma(rgb: RGB): number {
  return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
}

/** Solves A * x = b for small 4x4 system using Gaussian elimination with partial pivoting */
function solve4x4(A: Float64Array, b: Float64Array): Float64Array | null {
  const M = new Float64Array(20); // 4x5 augmented
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) M[r * 5 + c] = A[r * 4 + c];
    M[r * 5 + 4] = b[r];
  }

  for (let col = 0; col < 4; col++) {
    let pivotRow = col;
    let pivotAbs = Math.abs(M[col * 5 + col]);
    for (let r = col + 1; r < 4; r++) {
      const v = Math.abs(M[r * 5 + col]);
      if (v > pivotAbs) {
        pivotAbs = v;
        pivotRow = r;
      }
    }
    if (pivotAbs < 1e-10) return null;
    if (pivotRow !== col) {
      for (let k = col; k < 5; k++) {
        const tmp = M[col * 5 + k];
        M[col * 5 + k] = M[pivotRow * 5 + k];
        M[pivotRow * 5 + k] = tmp;
      }
    }
    const diag = M[col * 5 + col];
    for (let k = col; k < 5; k++) M[col * 5 + k] /= diag;
    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const factor = M[r * 5 + col];
      for (let k = col; k < 5; k++) {
        M[r * 5 + k] -= factor * M[col * 5 + k];
      }
    }
  }

  return new Float64Array([M[4], M[9], M[14], M[19]]);
}

function applyGammaLinear(rgb: RGB, gamma: [number, number, number]): [number, number, number] {
  const r = Math.pow(Math.max(0, Math.min(1, rgb.r / 255)), gamma[0]);
  const g = Math.pow(Math.max(0, Math.min(1, rgb.g / 255)), gamma[1]);
  const b = Math.pow(Math.max(0, Math.min(1, rgb.b / 255)), gamma[2]);
  return [r, g, b];
}

function applyMatrix4x3(
  lin: [number, number, number],
  W: Float64Array
): [number, number, number] {
  const r = lin[0] * W[0] + lin[1] * W[3] + lin[2] * W[6] + W[9];
  const g = lin[0] * W[1] + lin[1] * W[4] + lin[2] * W[7] + W[10];
  const b = lin[0] * W[2] + lin[1] * W[5] + lin[2] * W[8] + W[11];
  return [
    Math.max(0, Math.min(1, r)),
    Math.max(0, Math.min(1, g)),
    Math.max(0, Math.min(1, b)),
  ];
}

function makeIdentityTransform(pilot: PilotPatchSpec): LocalColorTransform {
  const W = new Float64Array([
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    0, 0, 0,
  ]);
  return {
    pilot,
    gamma: [2.2, 2.2, 2.2],
    matrix4x3: W,
    shiftX: 0,
    shiftY: 0,
    healthy: true,
    contrast: 255,
    residual: 0,
    observedRgb: [],
    calibratedRgb: [],
  };
}

/**
 * Estimates independent per-channel tone gamma [gammaR, gammaG, gammaB] from a pilot's neutral ramp [K, W, G50].
 * Straightens smartphone Blue-Light Filter, TrueTone, and OLED channel-specific tone curves!
 */
function estimateChannelGamma(blackV: number, midV: number, whiteV: number): number | null {
  if (whiteV - blackV <= 40 || whiteV >= 250) return null;
  const idealMidLinear = PILOT_ANCHOR_LINEAR[2][0];
  const sb = Math.max(0.004, Math.min(0.92, blackV / 255));
  const sm = Math.max(sb + 0.01, Math.min(0.96, midV / 255));
  const sw = Math.max(sm + 0.01, Math.min(0.995, whiteV / 255));

  const evalRatio = (g: number) => {
    const yb = Math.pow(sb, g);
    const ym = Math.pow(sm, g);
    const yw = Math.pow(sw, g);
    return (ym - yb) / Math.max(1e-6, yw - yb);
  };

  let lo = 1.25;
  let hi = 3.2;
  if (evalRatio(lo) <= idealMidLinear) return lo;
  if (evalRatio(hi) >= idealMidLinear) return hi;
  for (let it = 0; it < 14; it++) {
    const midG = 0.5 * (lo + hi);
    if (evalRatio(midG) > idealMidLinear) lo = midG;
    else hi = midG;
  }
  return 0.5 * (lo + hi);
}

/**
 * Fits local 3x4 inverse affine color matrix W from the 6 observed anchor samples using per-channel global gamma.
 * Downweights highlight-clipped anchors (White >= 252 under glare) so local affine inversion never skews!
 */
function fitLocalPatchTransform(
  pilot: PilotPatchSpec,
  obs: RGB[],
  shiftX: number,
  shiftY: number,
  gamma: [number, number, number]
): LocalColorTransform {
  const blackLum = luma(obs[0]);
  const whiteLum = luma(obs[1]);
  const contrast = whiteLum - blackLum;

  // Linearize all 6 observed anchors using global camera/display gamma
  const Y: [number, number, number, number][] = obs.map((c) => {
    const [r, g, b] = applyGammaLinear(c, gamma);
    return [r, g, b, 1.0];
  });

  // Downweight saturated/clipped anchor (e.g., White clipped at 255 under strong glare)
  const weights = obs.map((c, idx) => {
    if (idx === 1 && (c.r >= 252 || c.g >= 252 || c.b >= 252)) return 0.35;
    return 1.0;
  });

  // Build weighted 4x4 normal matrix (Y^T * W_diag * Y + lambda * I)
  const lambda = 5e-4;
  const YtY = new Float64Array(16);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      let s = 0;
      for (let k = 0; k < 6; k++) {
        s += weights[k] * Y[k][i] * Y[k][j];
      }
      if (i === j) s += lambda;
      YtY[i * 4 + j] = s;
    }
  }

  // Solve for each output channel c in {0=R, 1=G, 2=B}
  const W = new Float64Array(12);
  let solveOk = true;
  for (let ch = 0; ch < 3; ch++) {
    const YtX = new Float64Array(4);
    for (let i = 0; i < 4; i++) {
      let s = 0;
      for (let k = 0; k < 6; k++) {
        s += weights[k] * Y[k][i] * PILOT_ANCHOR_LINEAR[k][ch];
      }
      YtX[i] = s;
    }
    const sol = solve4x4(YtY, YtX);
    if (!sol) {
      solveOk = false;
      break;
    }
    for (let i = 0; i < 4; i++) {
      W[i * 3 + ch] = sol[i];
    }
  }

  if (!solveOk) {
    return {
      ...makeIdentityTransform(pilot),
      healthy: false,
      contrast,
      residual: 999,
      observedRgb: obs,
      calibratedRgb: obs,
    };
  }

  // Compute self-consistency residual across the 6 anchors
  let mse = 0;
  const calibratedRgb: RGB[] = [];
  for (let k = 0; k < 6; k++) {
    const obsLin: [number, number, number] = [Y[k][0], Y[k][1], Y[k][2]];
    const calLin = applyMatrix4x3(obsLin, W);
    const ideal = PILOT_ANCHOR_LINEAR[k];
    const dr = calLin[0] - ideal[0];
    const dg = calLin[1] - ideal[1];
    const db = calLin[2] - ideal[2];
    mse += (dr * dr + dg * dg + db * db) / 3;
    calibratedRgb.push({
      r: linearToSrgb(calLin[0]),
      g: linearToSrgb(calLin[1]),
      b: linearToSrgb(calLin[2]),
    });
  }
  const rmse = Math.sqrt(mse / 6);

  // Check spectral separation of Red/Green/Blue anchors to reject smudged/occluded pilots
  const redDom = obs[3].r - Math.min(obs[3].g, obs[3].b);
  const greenDom = obs[4].g - Math.min(obs[4].r, obs[4].b);
  const blueDom = obs[5].b - Math.min(obs[5].r, obs[5].g);
  const minChroma = Math.min(redDom, greenDom, blueDom);

  const healthy = contrast >= 42 && minChroma >= 22 && rmse <= 0.22;

  return {
    pilot,
    gamma,
    matrix4x3: W,
    shiftX,
    shiftY,
    healthy,
    contrast,
    residual: rmse,
    observedRgb: obs,
    calibratedRgb,
  };
}

/**
 * Blur-Invariant 50%-Midpoint Step-Edge Zero-Crossing Sub-Pixel Registration (+-0.85 cells).
 *
 * Mathematical property: a symmetric lens PSF blur of ANY sigma NEVER shifts the 50% midpoint
 * of a step edge between two solid 2x2 blocks!
 *  - Horizontal shift dx is solved independently from BOTH (Black|White) luma edge AND (Red|Green) chroma edge.
 *  - Vertical shift dy is solved independently from BOTH (Black|Red) R-channel edge AND (White|Green) B-channel edge.
 *  - Then all 6 calibration anchors are sampled dead-center inside their 2x2 solid blocks (zero neighbor bleed!).
 */
function findZeroCrossing(
  fn: (t: number) => number,
  loVal: number,
  hiVal: number,
  maxRange = 0.85
): number | null {
  const span = hiVal - loVal;
  if (Math.abs(span) < 32) return null;
  const mid = 0.5 * (loVal + hiVal);
  const steps = 9; // [-0.85 .. +0.85] step ~0.2125
  const ts: number[] = [];
  const vs: number[] = [];
  for (let i = 0; i < steps; i++) {
    const t = -maxRange + (2 * maxRange * i) / (steps - 1);
    ts.push(t);
    vs.push(fn(t) - mid);
  }
  // Find the crossing closest to t = 0 with the expected monotonic sign
  const wantInc = span > 0;
  let bestT: number | null = null;
  let bestAbs = Infinity;
  for (let i = 0; i < steps - 1; i++) {
    const v0 = vs[i];
    const v1 = vs[i + 1];
    const crosses = wantInc ? v0 <= 0 && v1 >= 0 : v0 >= 0 && v1 <= 0;
    if (crosses) {
      const denom = v1 - v0;
      const frac = Math.abs(denom) > 1e-6 ? -v0 / denom : 0.5;
      const tCross = ts[i] + frac * (ts[i + 1] - ts[i]);
      if (Math.abs(tCross) < bestAbs) {
        bestAbs = Math.abs(tCross);
        bestT = tCross;
      }
    }
  }
  return bestT;
}

function samplePilotWithMicroRegistration(
  pilot: PilotPatchSpec,
  sampler: CellSampler,
  enableSubpixelRefinement: boolean
): { obs: RGB[]; shiftX: number; shiftY: number } {
  const sampleCentersAt = (dx: number, dy: number): RGB[] => {
    const out: RGB[] = new Array(6);
    for (let ar = 0; ar < 2; ar++) {
      for (let ac = 0; ac < 3; ac++) {
        out[ar * 3 + ac] = sampler(
          pilot.topRow + ar * 2 + 1.0 + dy,
          pilot.leftCol + ac * 2 + 1.0 + dx
        );
      }
    }
    return out;
  };

  const baseObs = sampleCentersAt(0, 0);
  if (!enableSubpixelRefinement) {
    return { obs: baseObs, shiftX: 0, shiftY: 0 };
  }

  // Only refine when the pilot patch itself isn't totally occluded
  const baseContrast = luma(baseObs[1]) - luma(baseObs[0]);
  if (baseContrast < 35) {
    return { obs: baseObs, shiftX: 0, shiftY: 0 };
  }

  // Horizontal dx from Edge 1: Black (left 2x2) -> White (mid 2x2) across col = leftCol + 2.0
  const dx1 = findZeroCrossing(
    (t) => luma(sampler(pilot.topRow + 1.0, pilot.leftCol + 2.0 + t)),
    luma(baseObs[0]),
    luma(baseObs[1])
  );
  // Horizontal dx from Edge 2: Red (left 2x2) -> Green (mid 2x2) on (G - R) across col = leftCol + 2.0
  const dx2 = findZeroCrossing(
    (t) => {
      const c = sampler(pilot.topRow + 3.0, pilot.leftCol + 2.0 + t);
      return c.g - c.r;
    },
    baseObs[3].g - baseObs[3].r,
    baseObs[4].g - baseObs[4].r
  );

  let shiftX = 0;
  if (dx1 !== null && dx2 !== null && Math.abs(dx1 - dx2) < 0.55) {
    shiftX = 0.5 * (dx1 + dx2);
  } else if (dx1 !== null) {
    shiftX = dx1 * 0.7;
  } else if (dx2 !== null) {
    shiftX = dx2 * 0.7;
  }

  // Vertical dy from Edge 1: Black (top 2x2) -> Red (bot 2x2) on R channel across row = topRow + 2.0
  const dy1 = findZeroCrossing(
    (t) => sampler(pilot.topRow + 2.0 + t, pilot.leftCol + 1.0 + shiftX).r,
    baseObs[0].r,
    baseObs[3].r
  );
  // Vertical dy from Edge 2: White (top 2x2) -> Green (bot 2x2) on (R + B)/2 across row = topRow + 2.0
  const dy2 = findZeroCrossing(
    (t) => {
      const c = sampler(pilot.topRow + 2.0 + t, pilot.leftCol + 3.0 + shiftX);
      return 0.5 * (c.r + c.b);
    },
    0.5 * (baseObs[1].r + baseObs[1].b),
    0.5 * (baseObs[4].r + baseObs[4].b)
  );

  let shiftY = 0;
  if (dy1 !== null && dy2 !== null && Math.abs(dy1 - dy2) < 0.55) {
    shiftY = 0.5 * (dy1 + dy2);
  } else if (dy1 !== null) {
    shiftY = dy1 * 0.7;
  } else if (dy2 !== null) {
    shiftY = dy2 * 0.7;
  }

  // Clamp cleanly and re-sample exact 2x2 anchor centers at (shiftX, shiftY)
  shiftX = Math.max(-0.85, Math.min(0.85, shiftX));
  shiftY = Math.max(-0.85, Math.min(0.85, shiftY));

  return { obs: sampleCentersAt(shiftX, shiftY), shiftX, shiftY };
}

/**
 * Builds the full spatially-varying CalibrationField across the Q64 matrix.
 */
export function buildCalibrationField(
  layout: GridLayout,
  sampler: CellSampler,
  enableSubpixelRefinement = true
): CalibrationField {
  const patches: LocalColorTransform[] = [];
  const healthyPatches: LocalColorTransform[] = [];

  // Stage 1: Sample all micro-pilots with sub-pixel zero-crossing registration & gather per-channel unclipped gammas
  const rawSamples: { pilot: PilotPatchSpec; obs: RGB[]; shiftX: number; shiftY: number }[] = [];
  const gammasR: number[] = [];
  const gammasG: number[] = [];
  const gammasB: number[] = [];

  for (const pilot of layout.pilots) {
    const s = samplePilotWithMicroRegistration(pilot, sampler, enableSubpixelRefinement);
    rawSamples.push({ pilot, ...s });
    const gr = estimateChannelGamma(s.obs[0].r, s.obs[2].r, s.obs[1].r);
    const gg = estimateChannelGamma(s.obs[0].g, s.obs[2].g, s.obs[1].g);
    const gb = estimateChannelGamma(s.obs[0].b, s.obs[2].b, s.obs[1].b);
    if (gr !== null) gammasR.push(gr);
    if (gg !== null) gammasG.push(gg);
    if (gb !== null) gammasB.push(gb);
  }

  const medianOf = (arr: number[], fallback: number): number => {
    if (arr.length === 0) return fallback;
    arr.sort((a, b) => a - b);
    return arr[Math.floor(arr.length / 2)];
  };

  // Sensor/display tone curve is globally uniform per channel: independent median [gR, gG, gB]
  const gG = medianOf(gammasG, 2.2);
  const globalGamma: [number, number, number] = [
    medianOf(gammasR, gG),
    gG,
    medianOf(gammasB, gG),
  ];

  // Stage 2: Fit local spatially-varying 3x4 affine color inverse matrices using clean per-channel globalGamma
  for (const s of rawSamples) {
    const patch = fitLocalPatchTransform(s.pilot, s.obs, s.shiftX, s.shiftY, globalGamma);
    patches.push(patch);
    if (patch.healthy) {
      healthyPatches.push(patch);
    }
  }

  // Outlier rejection by median residual if we have enough healthy patches
  let filteredHealthy = healthyPatches;
  if (healthyPatches.length >= 5) {
    const residuals = healthyPatches.map((p) => p.residual).sort((a, b) => a - b);
    const medianRes = residuals[Math.floor(residuals.length / 2)];
    const threshold = Math.max(0.08, medianRes * 2.6);
    const kept = healthyPatches.filter((p) => p.residual <= threshold);
    if (kept.length >= 3) {
      for (const p of healthyPatches) {
        if (p.residual > threshold) p.healthy = false;
      }
      filteredHealthy = kept;
    }
  }

  // Compute global averaged fallback transform from healthy patches
  const dummyPilot: PilotPatchSpec = layout.pilots[0] ?? {
    id: 0,
    topRow: 0,
    leftCol: 0,
    centerRow: layout.gridSize / 2,
    centerCol: layout.gridSize / 2,
  };
  let globalFallback = makeIdentityTransform(dummyPilot);

  if (filteredHealthy.length > 0) {
    const avgW = new Float64Array(12);
    const avgG: [number, number, number] = [0, 0, 0];
    for (const p of filteredHealthy) {
      avgG[0] += p.gamma[0];
      avgG[1] += p.gamma[1];
      avgG[2] += p.gamma[2];
      for (let i = 0; i < 12; i++) avgW[i] += p.matrix4x3[i];
    }
    avgG[0] /= filteredHealthy.length;
    avgG[1] /= filteredHealthy.length;
    avgG[2] /= filteredHealthy.length;
    for (let i = 0; i < 12; i++) avgW[i] /= filteredHealthy.length;
    globalFallback = {
      ...makeIdentityTransform(dummyPilot),
      gamma: avgG,
      matrix4x3: avgW,
    };
  }

  const samples: PilotCalibrationSample[] = patches.map((p) => ({
    gridRow: p.pilot.centerRow,
    gridCol: p.pilot.centerCol,
    observedRgb: p.observedRgb,
    calibratedRgb: p.calibratedRgb,
    contrast: p.contrast,
    healthy: p.healthy,
    shiftX: p.shiftX,
    shiftY: p.shiftY,
  }));

  return {
    patches,
    healthyPatches: filteredHealthy,
    globalFallback,
    samples,
  };
}

/**
 * Evaluates local interpolated sub-pixel shift + local inverse color calibration at cell (gridRow, gridCol).
 */
export function calibrateCellColor(
  field: CalibrationField,
  gridRow: number,
  gridCol: number,
  sampler: CellSampler
): { rawLab: Oklab; calibratedLab: Oklab; calibratedLinear: [number, number, number] } {
  const healthy = field.healthyPatches;
  if (healthy.length === 0) {
    const rawRgb = sampler(gridRow + 0.5, gridCol + 0.5);
    const lin: [number, number, number] = [
      srgbToLinear(rawRgb.r),
      srgbToLinear(rawRgb.g),
      srgbToLinear(rawRgb.b),
    ];
    const lab = linearRgbToOklab(lin[0], lin[1], lin[2]);
    return { rawLab: lab, calibratedLab: lab, calibratedLinear: lin };
  }

  // Shepard IDW interpolation over all healthy pilot patches (fast: <= 81 patches, smooth everywhere)
  let sumW = 0;
  let shiftX = 0;
  let shiftY = 0;
  let gammaR = 0;
  let gammaG = 0;
  let gammaB = 0;
  const W = new Float64Array(12);
  const smoothingSq = 10; // Tight local tracking of wide-angle lens barrel distortion + local glare peaks

  for (let i = 0; i < healthy.length; i++) {
    const p = healthy[i];
    const dr = gridRow + 0.5 - p.pilot.centerRow;
    const dc = gridCol + 0.5 - p.pilot.centerCol;
    const d2 = dr * dr + dc * dc + smoothingSq;
    // Weight by inverse distance squared AND patch quality (1 / (residual + 0.03))
    const w = 1 / (d2 * (p.residual + 0.03));
    sumW += w;
    shiftX += w * p.shiftX;
    shiftY += w * p.shiftY;
    gammaR += w * p.gamma[0];
    gammaG += w * p.gamma[1];
    gammaB += w * p.gamma[2];
    const m = p.matrix4x3;
    for (let k = 0; k < 12; k++) {
      W[k] += w * m[k];
    }
  }

  const invSum = 1 / sumW;
  shiftX *= invSum;
  shiftY *= invSum;
  const gammaVec: [number, number, number] = [gammaR * invSum, gammaG * invSum, gammaB * invSum];
  for (let k = 0; k < 12; k++) W[k] *= invSum;

  const observed = sampler(gridRow + 0.5 + shiftY, gridCol + 0.5 + shiftX);
  const rawLab = linearRgbToOklab(
    srgbToLinear(observed.r),
    srgbToLinear(observed.g),
    srgbToLinear(observed.b)
  );
  const obsLin = applyGammaLinear(observed, gammaVec);
  const calLin = applyMatrix4x3(obsLin, W);
  const calibratedLab = linearRgbToOklab(calLin[0], calLin[1], calLin[2]);

  return { rawLab, calibratedLab, calibratedLinear: calLin };
}
