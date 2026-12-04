import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..', '..');
const compiledDir = path.join(repoRoot, 'scratch', 'parity_dist', 'cv');
const fixturePath = path.join(repoRoot, 'tests', 'fixtures', 'cv_parity_vectors.json');

const { calculateEar, calculateMar, estimateHeadPose } = await import(
  `file://${path.join(compiledDir, 'metrics.js')}`
);
const { HeadPoseCalibrator } = await import(
  `file://${path.join(compiledDir, 'calibration.js')}`
);
const { TemporalRiskEngine } = await import(
  `file://${path.join(compiledDir, 'temporalEngine.js')}`
);

const vectors = JSON.parse(fs.readFileSync(fixturePath, 'utf-8'));

// 1. EAR parity
let maxEarErr = 0;
for (const c of vectors.ear) {
  const got = calculateEar(c.points);
  const err = Math.abs(got - c.expected);
  maxEarErr = Math.max(maxEarErr, err);
  assert.ok(err < 1e-9, `EAR mismatch: got=${got}, expected=${c.expected}`);
}

// 2. MAR parity
let maxMarErr = 0;
for (const c of vectors.mar) {
  const got = calculateMar(c.points);
  const err = Math.abs(got - c.expected);
  maxMarErr = Math.max(maxMarErr, err);
  assert.ok(err < 1e-9, `MAR mismatch: got=${got}, expected=${c.expected}`);
}

// 3. Head Pose (solvePnP vs LM+RQ) parity
let maxPoseErr = 0;
for (const c of vectors.pose) {
  const res = estimateHeadPose(c.points, c.imageSize);
  assert.equal(res.success, true, `Head pose failed: ${res.errorMessage}`);
  const dp = Math.abs(res.pitch - c.expected.pitch);
  const dy = Math.abs(res.yaw - c.expected.yaw);
  const dr = Math.abs(res.roll - c.expected.roll);
  maxPoseErr = Math.max(maxPoseErr, dp, dy, dr);
  assert.ok(dp < 0.25 && dy < 0.25 && dr < 0.25,
    `Pose mismatch: got=(${res.pitch.toFixed(3)},${res.yaw.toFixed(3)},${res.roll.toFixed(3)}) vs expected=(${c.expected.pitch.toFixed(3)},${c.expected.yaw.toFixed(3)},${c.expected.roll.toFixed(3)})`
  );
}

// 4. Calibration parity
const cal = new HeadPoseCalibrator();
let calRes = null;
for (const inp of vectors.calibration.inputs) {
  const r = cal.update(
    inp.ts,
    { pitch: inp.pitch, yaw: inp.yaw, roll: inp.roll, tvec: [0, 0, 1000], success: true },
    inp.faceDetected
  );
  if (r) calRes = r;
}
assert.ok(calRes !== null, 'Calibration did not complete');
assert.equal(calRes.success, vectors.calibration.expected.success);
assert.equal(calRes.samplesCollected, vectors.calibration.expected.samplesCollected);
assert.ok(Math.abs(calRes.baselineYawDeg - vectors.calibration.expected.baselineYawDeg) < 1e-9);
assert.ok(Math.abs(calRes.baselinePitchDeg - vectors.calibration.expected.baselinePitchDeg) < 1e-9);

// 5. 150-frame TemporalRiskEngine trajectory parity
const engine = new TemporalRiskEngine();
let transitionsMatched = 0;
for (let i = 0; i < vectors.trajectory.inputs.length; i += 1) {
  const inp = vectors.trajectory.inputs[i];
  const exp = vectors.trajectory.expected[i];
  const got = engine.processMeasurement(inp);

  assert.equal(got.riskLevel, exp.riskLevel, `Frame ${i} riskLevel mismatch`);
  assert.deepEqual([...got.activeReasons].sort(), exp.reasons, `Frame ${i} reasons mismatch`);
  assert.equal(got.blinkCount, exp.blinkCount, `Frame ${i} blinkCount mismatch`);
  assert.equal(got.perclos.is_valid, exp.perclosValid, `Frame ${i} perclosValid mismatch`);
  if (exp.perclos !== null && got.perclos.value !== null) {
    assert.ok(Math.abs(got.perclos.value - exp.perclos) < 1e-4, `Frame ${i} PERCLOS mismatch`);
  } else {
    assert.equal(got.perclos.value, exp.perclos);
  }
  const gotTrans = got.stateTransition ? got.stateTransition.currentState : null;
  assert.equal(gotTrans, exp.transition, `Frame ${i} transition mismatch`);
  if (gotTrans !== null) transitionsMatched += 1;
}

console.log(
  JSON.stringify({
    status: 'PASS',
    maxEarErr,
    maxMarErr,
    maxPoseDegErr: Number(maxPoseErr.toFixed(6)),
    calibrationSamples: calRes.samplesCollected,
    trajectoryFrames: vectors.trajectory.inputs.length,
    transitionsMatched,
  })
);
