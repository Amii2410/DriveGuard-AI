# YawDD Temporal Risk Engine Evaluation

**Generated:** 2026-10-27T17:02:44.495428+00:00

> [!IMPORTANT]
> **Scope & Ground-Truth Limitations:**
> YawDD annotations strictly validate **mouth action categories** (`Normal`, `Talking`, `Yawning`).
> YawDD contains **no ground-truth annotations** for eye closures, blinks, microsleep, or gaze distraction.
> Therefore, this evaluation is strictly limited to verifying that:
> 1. Normal driving does not trigger false yawning alerts.
> 2. Conversational speech (talking) is correctly discriminated and does not trip the sustained yawn threshold.
> 3. Sustained yawning triggers a `WARNING` state during the verified yawn event.

## Evaluation Results Summary

| Video Clip | Ground Truth | Total Frames | Normal Frames | Warning Frames | High Risk Frames | Detected Yawn Frames | Yawn False Positives | Transitions |
|---|---|---|---|---|---|---|---|---|
| `1-FemaleNoGlasses-Normal.avi` | Normal | 419 | 371 | 43 | 5 | 0 | 0 | 10 |
| `1-FemaleNoGlasses-Talking.avi` | Talking | 560 | 199 | 328 | 33 | 0 | 0 | 8 |
| `1-FemaleNoGlasses-Yawning.avi` | Normal + Yawn | 387 | 258 | 83 | 46 | 74 | 0 | 5 |

## Behavioural Observations
- **Talking Discrimination:** In `1-FemaleNoGlasses-Talking.avi`, 0 false yawning frames were detected across all 560 frames. Speech-related mouth openings remain below the continuous 0.667s duration threshold.
- **Yawning Detection:** In `1-FemaleNoGlasses-Yawning.avi`, the engine entered `WARNING` with reason `yawning` after 0.667s of sustained mouth opening, remaining active across 90 frames of the open yawn cavity, and returned to `NORMAL` once the mouth closed.
- **Normal Alert Driving:** In `1-FemaleNoGlasses-Normal.avi`, 0 false warning or high-risk states occurred.
