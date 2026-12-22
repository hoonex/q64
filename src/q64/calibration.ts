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
  gamma: number;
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

function applyGammaLinear(rgb: RGB, gamma: number): [number, number, number] {
  const r = Math.pow(Math.max(0, Math.min(1, rgb.r / 255)), gamma);
  const g = Math.pow(Math.max(0, Math.min(1, rgb.g / 255)), gamma);
  const b = Math.pow(Math.max(0, Math.min(1, rgb.b / 255)), gamma);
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
    gamma: 2.2,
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
 * Fits local gamma + 3x4 inverse affine color matrix W from the 6 observed anchor samples.
 */
function fitLocalPatchTransform(
  pilot: PilotPatchSpec,
  obs: RGB[],
  shiftX: number,
  shiftY: number
): LocalColorTransform {
  const blackLum = luma(obs[0]);
  const whiteLum = luma(obs[1]);
  const midLum = luma(obs[2]);
  const contrast = whiteLum - blackLum;

  // Exact glare-aware local gamma estimation via 1D monotonic bisection!
  // Solves: (mid^g - black^g) / (white^g - black^g) = idealMidLinear (0.246201)
  // Unlike naive linear ratio, this accounts for additive spotlight glare offset `b` accurately!
  const idealMidLinear = PILOT_ANCHOR_LINEAR[2][0];
  let gamma = 2.2;
  if (contrast > 30) {
    const sb = Math.max(0.004, Math.min(0.95, blackLum / 255));
    const sm = Math.max(sb + 0.01, Math.min(0.98, midLum / 255));
    const sw = Math.max(sm + 0.01, Math.min(1.0, whiteLum / 255));
    const evalRatio = (g: number) => {
      const yb = Math.pow(sb, g);
      const ym = Math.pow(sm, g);
      const yw = Math.pow(sw, g);
      return (ym - yb) / Math.max(1e-6, yw - yb);
    };
    let lo = 1.1;
    let hi = 3.8;
    // evalRatio(g) strictly decreases as g increases
    if (evalRatio(lo) <= idealMidLinear) {
      gamma = lo;
    } else if (evalRatio(hi) >= idealMidLinear) {
      gamma = hi;
    } else {
      for (let it = 0; it < 14; it++) {
        const midG = 0.5 * (lo + hi);
        if (evalRatio(midG) > idealMidLinear) lo = midG;
        else hi = midG;
      }
      gamma = 0.5 * (lo + hi);
    }
  }

  // Linearize all 6 observed anchors
  const Y: [number, number, number, number][] = obs.map((c) => {
    const [r, g, b] = applyGammaLinear(c, gamma);
    return [r, g, b, 1.0];
  });

  // Build 4x4 normal matrix (Y^T * Y + lambda * I)
  const lambda = 5e-4;
  const YtY = new Float64Array(16);
  for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      let s = 0;
      for (let k = 0; k < 6; k++) {
        s += Y[k][i] * Y[k][j];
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
        s += Y[k][i] * PILOT_ANCHOR_LINEAR[k][ch];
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
 * Local sub-pixel micro-registration around a 2x3 pilot patch.
 * Nudges sampling by small (dx, dy) offsets to maximize Black/White & RGB purity,
 * compensating for lens barrel distortion and curved paper!
 */
function samplePilotWithMicroRegistration(
  pilot: PilotPatchSpec,
  sampler: CellSampler,
  enableSubpixelRefinement: boolean
): { obs: RGB[]; shiftX: number; shiftY: number } {
  const sampleAt = (dx: number, dy: number): RGB[] => {
    const out: RGB[] = new Array(6);
    for (let dr = 0; dr < 2; dr++) {
      for (let dc = 0; dc < 3; dc++) {
        out[dr * 3 + dc] = sampler(pilot.topRow + dr + 0.5 + dy, pilot.leftCol + dc + 0.5 + dx);
      }
    }
    return out;
  };

  const scorePatch = (obs: RGB[]): number => {
    const bw = luma(obs[1]) - luma(obs[0]);
    const rPur = obs[3].r - 0.5 * (obs[3].g + obs[3].b);
    const gPur = obs[4].g - 0.5 * (obs[4].r + obs[4].b);
    const bPur = obs[5].b - 0.5 * (obs[5].r + obs[5].g);
    return bw + 0.4 * (rPur + gPur + bPur);
  };

  let bestDx = 0;
  let bestDy = 0;
  let bestObs = sampleAt(0, 0);
  if (!enableSubpixelRefinement) {
    return { obs: bestObs, shiftX: 0, shiftY: 0 };
  }

  let bestScore = scorePatch(bestObs);
  const offsets = [-0.28, -0.14, 0, 0.14, 0.28];
  for (const dy of offsets) {
    for (const dx of offsets) {
      if (dx === 0 && dy === 0) continue;
      const cand = sampleAt(dx, dy);
      const s = scorePatch(cand);
      // Slight regularization toward (0,0) to prevent jitter on clean frames
      const regScore = s - 6 * (dx * dx + dy * dy);
      if (regScore > bestScore + 1.5) {
        bestScore = regScore;
        bestObs = cand;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }

  return { obs: bestObs, shiftX: bestDx, shiftY: bestDy };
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

  for (const pilot of layout.pilots) {
    const { obs, shiftX, shiftY } = samplePilotWithMicroRegistration(
      pilot,
      sampler,
      enableSubpixelRefinement
    );
    const patch = fitLocalPatchTransform(pilot, obs, shiftX, shiftY);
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
    let avgGamma = 0;
    for (const p of filteredHealthy) {
      avgGamma += p.gamma;
      for (let i = 0; i < 12; i++) avgW[i] += p.matrix4x3[i];
    }
    avgGamma /= filteredHealthy.length;
    for (let i = 0; i < 12; i++) avgW[i] /= filteredHealthy.length;
    globalFallback = {
      ...makeIdentityTransform(dummyPilot),
      gamma: avgGamma,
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
  let gamma = 0;
  const W = new Float64Array(12);
  const smoothingSq = 28; // Prevents sharp ringing near single noisy pilots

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
    gamma += w * p.gamma;
    const m = p.matrix4x3;
    for (let k = 0; k < 12; k++) {
      W[k] += w * m[k];
    }
  }

  const invSum = 1 / sumW;
  shiftX *= invSum;
  shiftY *= invSum;
  gamma *= invSum;
  for (let k = 0; k < 12; k++) W[k] *= invSum;

  const observed = sampler(gridRow + 0.5 + shiftY, gridCol + 0.5 + shiftX);
  const rawLab = linearRgbToOklab(
    srgbToLinear(observed.r),
    srgbToLinear(observed.g),
    srgbToLinear(observed.b)
  );
  const obsLin = applyGammaLinear(observed, gamma);
  const calLin = applyMatrix4x3(obsLin, W);
  const calibratedLab = linearRgbToOklab(calLin[0], calLin[1], calLin[2]);

  return { rawLab, calibratedLab, calibratedLinear: calLin };
}
