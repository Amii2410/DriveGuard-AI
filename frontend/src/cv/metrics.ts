/**
 * Pure TypeScript Geometric & Spatial Metrics for DriveGuard AI.
 *
 * Parity port of `src/detection/metrics.py` and landmark constants from
 * `src/detection/face_mesh.py`:
 * - Eye Aspect Ratio (EAR, Soukupova & Cech 2016)
 * - Mouth Aspect Ratio (MAR, 6-point & 8-point)
 * - 3D Head Pose Estimation (Perspective-n-Point via Levenberg-Marquardt + RQ Euler decomposition)
 */

export type Point2D = readonly [number, number] | readonly [number, number, number];
export type Point3D = readonly [number, number, number];

export const RIGHT_EYE_LANDMARKS_6: readonly number[] = [33, 160, 158, 133, 153, 144];
export const LEFT_EYE_LANDMARKS_6: readonly number[] = [263, 387, 385, 362, 380, 373];
export const MOUTH_INNER_LANDMARKS_8: readonly number[] = [78, 81, 13, 311, 308, 402, 14, 178];
export const MOUTH_OUTER_LANDMARKS_8: readonly number[] = [61, 39, 0, 269, 291, 405, 17, 181];
export const HEAD_POSE_LANDMARKS_6: readonly number[] = [1, 152, 263, 33, 291, 61];

/**
 * OpenCV camera-aligned canonical 3D face model (+X right, +Y down, +Z forward from camera).
 * Order: Nose tip (1), Chin (152), Left eye outer (263), Right eye outer (33),
 * Left mouth corner (291), Right mouth corner (61).
 */
export const OPENCV_CANONICAL_FACE_MODEL_3D: readonly Point3D[] = [
  [-0.0, -0.0, -0.0],
  [-0.0, 330.0, 65.0],
  [225.0, -170.0, 135.0],
  [-225.0, -170.0, 135.0],
  [150.0, 150.0, 125.0],
  [-150.0, 150.0, 125.0],
];

export interface BrowserHeadPoseResult {
  pitch: number;
  yaw: number;
  roll: number;
  tvec: [number, number, number];
  success: boolean;
  reprojectionErrorPx?: number;
  errorMessage?: string;
}

function dist2D(a: Point2D, b: Point2D): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return Math.hypot(dx, dy);
}

function validatePoints2D(points: readonly Point2D[], expectedCounts?: readonly number[]): void {
  if (!Array.isArray(points) || points.length === 0) {
    throw new Error('Landmark coordinates must be a non-empty array.');
  }
  if (expectedCounts && !expectedCounts.includes(points.length)) {
    throw new Error(`Expected ${expectedCounts.join(' or ')} points, got ${points.length}.`);
  }
  for (let i = 0; i < points.length; i += 1) {
    const p = points[i];
    if (!p || p.length < 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
      throw new Error(`Landmark at index ${i} must have finite x, y coordinates.`);
    }
  }
}

export function calculateEar(eyeLandmarks: readonly Point2D[], epsilon = 1e-7): number {
  validatePoints2D(eyeLandmarks, [6]);
  const v1 = dist2D(eyeLandmarks[1], eyeLandmarks[5]);
  const v2 = dist2D(eyeLandmarks[2], eyeLandmarks[4]);
  const h = dist2D(eyeLandmarks[0], eyeLandmarks[3]);

  if (h <= epsilon) {
    throw new Error(`Degenerate eye geometry: horizontal span ${h.toExponential(2)} <= ${epsilon.toExponential(2)}.`);
  }
  return (v1 + v2) / (2.0 * h);
}

export function calculateMar(mouthLandmarks: readonly Point2D[], epsilon = 1e-7): number {
  validatePoints2D(mouthLandmarks, [6, 8]);
  let verticalSum = 0;
  let h = 0;

  if (mouthLandmarks.length === 6) {
    const v1 = dist2D(mouthLandmarks[1], mouthLandmarks[5]);
    const v2 = dist2D(mouthLandmarks[2], mouthLandmarks[4]);
    h = dist2D(mouthLandmarks[0], mouthLandmarks[3]);
    verticalSum = v1 + v2;
  } else {
    const v1 = dist2D(mouthLandmarks[1], mouthLandmarks[7]);
    const v2 = dist2D(mouthLandmarks[2], mouthLandmarks[6]);
    const v3 = dist2D(mouthLandmarks[3], mouthLandmarks[5]);
    h = dist2D(mouthLandmarks[0], mouthLandmarks[4]);
    verticalSum = v1 + v2 + v3;
  }

  if (h <= epsilon) {
    throw new Error(`Degenerate mouth geometry: horizontal span ${h.toExponential(2)} <= ${epsilon.toExponential(2)}.`);
  }
  return verticalSum / (2.0 * h);
}

/**
 * Converts Euler angles (pitch, yaw, roll in radians) matching OpenCV's
 * R = Rz(roll) * Ry(yaw) * Rx(pitch) convention into a 3x3 rotation matrix.
 */
function eulerRadToMatrix(rx: number, ry: number, rz: number): number[] {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  return [
    cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
    sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
    -sy,     cy * sx,                cy * cx,
  ];
}

/**
 * Solves 6x6 symmetric positive-definite linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solveLinear6(A: number[][], b: number[]): number[] | null {
  const n = 6;
  const M = A.map((row, idx) => [...row, b[idx]]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r += 1) {
      const val = Math.abs(M[r][col]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const diag = M[col][col];
    for (let j = col; j <= n; j += 1) {
      M[col][j] /= diag;
    }
    for (let r = 0; r < n; r += 1) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j += 1) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function computeResiduals(
  params: number[], // [rx, ry, rz, tx, ty, tz]
  modelPoints: readonly Point3D[],
  imagePoints: readonly Point2D[],
  fx: number,
  fy: number,
  cx: number,
  cy: number
): { residuals: number[]; rss: number } {
  const [rx, ry, rz, tx, ty, tz] = params;
  const R = eulerRadToMatrix(rx, ry, rz);
  const residuals: number[] = [];
  let rss = 0;

  for (let i = 0; i < modelPoints.length; i += 1) {
    const [X, Y, Z] = modelPoints[i];
    const xc = R[0] * X + R[1] * Y + R[2] * Z + tx;
    const yc = R[3] * X + R[4] * Y + R[5] * Z + ty;
    const zc = R[6] * X + R[7] * Y + R[8] * Z + tz;
    const safeZ = zc > 1.0 ? zc : 1.0;

    const u = fx * (xc / safeZ) + cx;
    const v = fy * (yc / safeZ) + cy;
    const ru = u - imagePoints[i][0];
    const rv = v - imagePoints[i][1];
    residuals.push(ru, rv);
    rss += ru * ru + rv * rv;
  }
  return { residuals, rss };
}

function optimizePnPLM(
  initParams: number[],
  modelPoints: readonly Point3D[],
  imagePoints: readonly Point2D[],
  fx: number,
  fy: number,
  cx: number,
  cy: number
): { params: number[]; rss: number } {
  const params = [...initParams];
  let { residuals, rss } = computeResiduals(params, modelPoints, imagePoints, fx, fy, cx, cy);
  let lambda = 1e-2;
  const eps = 1e-5;

  for (let iter = 0; iter < 32; iter += 1) {
    const m = residuals.length;
    const J: number[][] = Array.from({ length: m }, () => [0, 0, 0, 0, 0, 0]);

    for (let j = 0; j < 6; j += 1) {
      const pPerturbed = [...params];
      const step = j < 3 ? eps : eps * 100.0;
      pPerturbed[j] += step;
      const { residuals: resP } = computeResiduals(
        pPerturbed,
        modelPoints,
        imagePoints,
        fx,
        fy,
        cx,
        cy
      );
      for (let i = 0; i < m; i += 1) {
        J[i][j] = (resP[i] - residuals[i]) / step;
      }
    }

    const H: number[][] = Array.from({ length: 6 }, () => [0, 0, 0, 0, 0, 0]);
    const g: number[] = [0, 0, 0, 0, 0, 0];

    for (let r = 0; r < 6; r += 1) {
      let grad = 0;
      for (let i = 0; i < m; i += 1) {
        grad += J[i][r] * residuals[i];
      }
      g[r] = -grad;
      for (let c = r; c < 6; c += 1) {
        let sum = 0;
        for (let i = 0; i < m; i += 1) {
          sum += J[i][r] * J[i][c];
        }
        H[r][c] = sum;
        H[c][r] = sum;
      }
      H[r][r] += lambda * Math.max(1.0, H[r][r]);
    }

    const delta = solveLinear6(H, g);
    if (!delta) break;

    const candidate = params.map((p, idx) => p + delta[idx]);
    // Keep face in front of camera
    if (candidate[5] < 150.0) {
      candidate[5] = Math.max(150.0, params[5]);
    }
    const nextEval = computeResiduals(candidate, modelPoints, imagePoints, fx, fy, cx, cy);

    if (nextEval.rss < rss) {
      const relImprove = (rss - nextEval.rss) / Math.max(1e-9, rss);
      for (let j = 0; j < 6; j += 1) params[j] = candidate[j];
      residuals = nextEval.residuals;
      rss = nextEval.rss;
      lambda = Math.max(1e-6, lambda * 0.3);
      if (relImprove < 1e-7 && rss < 1.0) break;
    } else {
      lambda = Math.min(1e6, lambda * 5.0);
    }
  }

  return { params, rss };
}

/**
 * Estimates 3D head pose (pitch, yaw, roll in degrees) matching OpenCV
 * `cv2.solvePnP(..., OPENCV_CANONICAL_FACE_MODEL_3D)` + `cv2.RQDecomp3x3`.
 */
export function estimateHeadPose(
  imagePoints: readonly Point2D[],
  imageSize: readonly [number, number],
  modelPoints: readonly Point3D[] = OPENCV_CANONICAL_FACE_MODEL_3D
): BrowserHeadPoseResult {
  try {
    validatePoints2D(imagePoints);
    const [width, height] = imageSize;
    if (width <= 0 || height <= 0 || imagePoints.length !== modelPoints.length || imagePoints.length < 4) {
      return {
        pitch: 0,
        yaw: 0,
        roll: 0,
        tvec: [0, 0, 0],
        success: false,
        errorMessage: 'Invalid image dimensions or landmark count for head pose estimation.',
      };
    }

    const fx = width;
    const fy = width;
    const cx = width / 2.0;
    const cy = height / 2.0;

    // Initial depth from inter-ocular pixel span vs canonical 450mm eye corner separation
    const eyeSpanPx = Math.max(20.0, dist2D(imagePoints[2], imagePoints[3]));
    const initTz = (450.0 * fx) / eyeSpanPx;
    const nose = imagePoints[0];
    const initTx = ((nose[0] - cx) * initTz) / fx;
    const initTy = ((nose[1] - cy) * initTz) / fy;

    // Roll initialization from eye corner line
    const dyEye = imagePoints[2][1] - imagePoints[3][1];
    const dxEye = imagePoints[2][0] - imagePoints[3][0];
    const initRoll = Math.atan2(dyEye, dxEye);

    const seeds: number[][] = [
      [0, 0, initRoll, initTx, initTy, initTz],
      [0.25, 0.45, initRoll, initTx, initTy, initTz],
      [0.25, -0.45, initRoll, initTx, initTy, initTz],
    ];

    let best = optimizePnPLM(seeds[0], modelPoints, imagePoints, fx, fy, cx, cy);
    if (best.rss > 40.0) {
      for (let s = 1; s < seeds.length; s += 1) {
        const cand = optimizePnPLM(seeds[s], modelPoints, imagePoints, fx, fy, cx, cy);
        if (cand.rss < best.rss) best = cand;
      }
    }

    const [rx, ry, rz, tx, ty, tz] = best.params;
    const R = eulerRadToMatrix(rx, ry, rz);

    // Exact OpenCV RQDecomp3x3 angle extraction matching R = Rz * Ry * Rx
    const syClamp = Math.max(-1.0, Math.min(1.0, -R[6]));
    const yawRad = Math.asin(syClamp);
    let pitchRad: number;
    let rollRad: number;
    if (Math.abs(Math.cos(yawRad)) > 1e-6) {
      pitchRad = Math.atan2(R[7], R[8]);
      rollRad = Math.atan2(R[3], R[0]);
    } else {
      pitchRad = Math.atan2(-R[5], R[4]);
      rollRad = 0;
    }

    const radToDeg = 180.0 / Math.PI;
    const rmsePx = Math.sqrt(best.rss / imagePoints.length);

    if (tz <= 0 || !Number.isFinite(pitchRad) || !Number.isFinite(yawRad) || !Number.isFinite(rollRad)) {
      return {
        pitch: 0,
        yaw: 0,
        roll: 0,
        tvec: [0, 0, 0],
        success: false,
        errorMessage: 'Head pose solver failed to converge in front of camera.',
      };
    }

    return {
      pitch: pitchRad * radToDeg,
      yaw: yawRad * radToDeg,
      roll: rollRad * radToDeg,
      tvec: [tx, ty, tz],
      success: true,
      reprojectionErrorPx: rmsePx,
    };
  } catch (err) {
    return {
      pitch: 0,
      yaw: 0,
      roll: 0,
      tvec: [0, 0, 0],
      success: false,
      errorMessage: err instanceof Error ? err.message : 'Head pose error',
    };
  }
}
