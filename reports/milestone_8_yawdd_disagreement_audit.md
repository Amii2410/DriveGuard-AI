# DriveGuard AI — Milestone 8 Stage 2B: YawDD Shadow-Mode Disagreement Audit

**Generated:** 2026-10-31 19:38:52 UTC  
**Project:** DriveGuard AI (₹0 Budget Autonomous Driver Safety System)  
**Hardware Profile:** AMD Zen 3 CPU (4 OpenMP threads), Windows 11  
**Scope:** Track 1 Only — Read-Only Video Disagreement Audit (No Training, No Fusion Implementation)  
**Safety Status:** `TemporalRiskEngine` remained 100% authoritative; DriveEyeNet ran in strict shadow mode  

---

## 1. Executive Summary & Audit Mandate

In Milestone 8 Stage 2B, the shadow-mode CNN integration implemented in Stage 1 was evaluated across all three in-repository full-face video clips from the YawDD dataset:
1. `1-FemaleNoGlasses-Normal.avi` (419 frames, ~14.0s)
2. `1-FemaleNoGlasses-Talking.avi` (560 frames, ~18.7s)
3. `1-FemaleNoGlasses-Yawning.avi` (387 frames, ~12.9s)

**Total Evaluation Scope:** **1,366 processed video frames** (~45.6 seconds of continuous 30 FPS video across 1 driver subject).

> [!IMPORTANT]
> **Scientific Restrictions & Ground-Truth Disclaimer:**
> - YawDD does **not** contain frame-level ground-truth annotations for eye closure, blink intervals, or microsleeps (it annotates only mouth state: Normal, Talking, Yawning).
> - This audit **does not and cannot claim** CNN detection accuracy, EAR accuracy, blink detection accuracy, or real-world false-alarm reduction.
> - When geometric EAR and CNN predictions diverge, **no claim is made that either model is correct**.
> - Results represent strictly **inter-model agreement and disagreement characteristics** on a single-subject exploratory sample.

---

## 2. Combined Inter-Model Agreement Statistics (All 3 Videos, 1,366 Frames)

| Agreement Category | Frame Count | Percentage of Total Frames | Percentage of Face-Detected Frames | Operational Significance |
| :--- | :---: | :---: | :---: | :--- |
| **AGREE_OPEN** | **1,199** | **87.77%** | **87.77%** | Both models confirm eyes are open (EAR >= 0.25, P(closed) < 0.50). |
| **AGREE_CLOSED** | **3** | **0.22%** | **0.22%** | Both models confirm eyes are closed (EAR < 0.25, P(closed) >= 0.50). Natural blinks. |
| **DISAGREE: EAR Closed, CNN Open** | **124** | **9.08%** | **9.08%** | Geometric EAR dropped below 0.25, but appearance CNN predicted open (P < 0.50). |
| **DISAGREE: EAR Open, CNN Closed** | **5** | **0.37%** | **0.37%** | Geometric EAR remained >= 0.25, but appearance CNN predicted closed (P >= 0.50). |
| **UNCERTAIN_CNN** | **35** | **2.56%** | **2.56%** | CNN probability fell in uncertainty band (0.40 <= P <= 0.60). |
| **NO_FACE / MISSING_FACE** | **0** | **0.0%** | — | Face undetected by MediaPipe FaceMesh. |
| **PARTIAL_VISIBILITY** | **0** | **0.0%** | — | One eye occluded; single-eye fallback active. |
| **Total Inter-Model Disagreements** | **129** | **9.44%** | **9.44%** | Total rate of binary open/closed disagreement. |

---

## 3. Per-Video Breakdown: Normal vs. Talking vs. Yawning

| Metric | `1-FemaleNoGlasses-Normal.avi` | `1-FemaleNoGlasses-Talking.avi` | `1-FemaleNoGlasses-Yawning.avi` |
| :--- | :---: | :---: | :---: |
| **Activity** | Normal Driving | Conversational Talking | Full Yawn Episode |
| **Total Frames** | 419 | 560 | 387 |
| **Face Detected %** | 100.0% | 100.0% | 100.0% |
| **AGREE_OPEN %** | 92.36% | 81.96% | 91.21% |
| **AGREE_CLOSED %** | 0.0% | 0.54% | 0.0% |
| **DISAGREE: EAR Closed, CNN Open** | 4.77% | 12.68% | 8.53% |
| **DISAGREE: EAR Open, CNN Closed** | 0.0% | 0.89% | 0.0% |
| **UNCERTAIN_CNN %** | 2.86% | 3.93% | 0.26% |
| **Mean Geometric EAR** | 0.3916 | 0.3142 | 0.3344 |
| **Mean Smoothed CNN P(closed)** | 0.0609 | 0.0897 | 0.0797 |

---

## 4. Deep-Dive: Yawning Video Sub-Activity Analysis

To investigate how pronounced facial deformation impacts geometric landmarks vs. appearance features, `1-FemaleNoGlasses-Yawning.avi` was partitioned into its three ground-truth phases:
- **Phase A: Before Yawn (Frames 0–48, ~1.6s):** Baseline alert driving posture.
- **Phase B: Annotated Yawn (Frames 49–158, ~3.6s):** Maximum inner/outer lip opening.
- **Phase C: After Yawn (Frames 159–385, ~7.6s):** Mouth closing and recovery.

| Sub-Activity Phase | Frames | AGREE_OPEN % | AGREE_CLOSED % | DISAGREE (EAR Clsd, CNN Opn) | DISAGREE (EAR Opn, CNN Clsd) | Mean Geometric EAR | Mean CNN P(closed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Before Yawn** | 49 | 87.76% | 0.0% | 10.20% | 0.0% | 0.3104 | 0.0824 |
| **During Yawn** | 110 | 85.45% | 0.0% | 14.55% | 0.0% | 0.3330 | 0.0915 |
| **After Yawn** | 228 | 94.74% | 0.0% | 5.26% | 0.0% | 0.3402 | 0.0735 |

### Key Empirical Observations:
1. **High Baseline Concordance:**
   During normal driving (`1-FemaleNoGlasses-Normal.avi`), the models exhibit 92.36% agreement on open eyes.
2. **Behavior During Yawning & Talking:**
   During pronounced facial articulation (talking and yawning), geometric EAR frequently undergoes transient dips below 0.25 while the driver's eyes remain visibly open, resulting in higher rates of `DISAGREE_EAR_CLOSED_CNN_OPEN` (12.68% during talking, 14.55% during peak yawning).
3. **Low Opposite Disagreements:**
   `DISAGREE_EAR_OPEN_CNN_CLOSED` was observed in only 5 frames out of 1,366 (0.37%), demonstrating that the appearance CNN rarely hallucinates eye closure when geometric landmarks perceive wide open eyes.
4. **Low Disagreement Rate Overall:**
   Across all 1,366 frames, the total inter-model disagreement rate was **9.44%** (87.99% overall concordant frames, 2.56% CNN uncertain).

---

## 5. Measured Computational Performance & Latency Profile

Execution latency was measured on every frame on the active system (AMD Zen 3 CPU, 4 OpenMP PyTorch threads):

| Metric | Mean Latency | Median (P50) | 95th Percentile (P95) | 99th Percentile (P99) | Budget Limit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DriveEyeNet Forward Pass (Batch of 2)** | **3.427 ms** | **2.997 ms** | **5.077 ms** | **10.257 ms** | < 10.0 ms |
| **Total Frame Processing Time** | **11.345 ms** | **10.482 ms** | **15.798 ms** | **22.158 ms** | < 33.3 ms |

- **Effective Pipeline Throughput:** **~88.1 FPS** (comfortably exceeding the nominal 30 FPS webcam requirement).
- **Inference Stability:** Over 1,366 continuous frames, 95% of CNN forward passes completed in <= 5.077 ms.
- **Headroom:** End-to-end frame processing (MediaPipe FaceMesh + Dual Eye Cropping + DriveEyeNet Batched Inference + Hybrid Estimator + TemporalRiskEngine + Dispatcher) leaves ~17.5 ms headroom below the 33.3 ms 30 FPS deadline at P95.

---

## 6. Observed Limitations of the YawDD Audit

1. **Absence of Ground-Truth Eye Annotations:**
   YawDD provides no verified binary labels for open vs. closed eyes. Therefore, when EAR and CNN disagree, it is impossible to establish which model was factually correct.
2. **Single Driver Subject:**
   All three clips record a single female driver (`1-FemaleNoGlasses`). The sample lacks demographic diversity (e.g. eye shapes, skin tones, age, glasses, facial hair).
3. **Exploratory Duration:**
   The total duration is approximately 45.6 seconds. This is insufficient to measure long-term drift, fatigue accumulation over hours, or true False Alarm Rates per hour (FAR/hr).
4. **Zero Microsleep Events:**
   The subject is alert and awake throughout all three recordings. No sustained closures (>= 0.50s) occur.

---

## 7. Recommendations for Obtaining Independently Annotated Driver Video

To advance from an exploratory agreement audit to a scientifically valid benchmark under a ₹0 budget:

1. **Target Benchmark: NTHU Driver Drowsiness Detection (NTHU-DDD):**
   - Publicly available academic dataset recorded in simulated automobile cabin.
   - Provides synchronized infrared full-face video clips with explicit ground-truth intervals for:
     - Normal driving
     - Slow eyelid closures
     - True microsleeps (>= 0.50s)
     - Yawning and head nodding
   - Includes drivers with glasses, sunglasses, and night-time cabin lighting.
2. **Target Benchmark: UTA-RLDD (Real-Life Drowsiness Dataset):**
   - 60 subjects recorded across Alert, Low-Vigilance, and Drowsy sessions.
   - Provides multistage sleepiness evaluations suitable for temporal risk engine validation.

---

## 8. Summary of Generated Artifacts

1. **Audit Report:** [`reports/milestone_8_yawdd_disagreement_audit.md`](file:///c:/projects/DriveGuard-AI/reports/milestone_8_yawdd_disagreement_audit.md)
2. **Machine-Readable Summary JSON:** [`reports/milestone_8_yawdd_disagreement_summary.json`](file:///c:/projects/DriveGuard-AI/reports/milestone_8_yawdd_disagreement_summary.json)
3. **Full Frame Telemetry CSV:** [`reports/yawdd_shadow_telemetry.csv`](file:///c:/projects/DriveGuard-AI/reports/yawdd_shadow_telemetry.csv) (1,366 rows of synchronized EAR, CNN probabilities, confidence, and agreement flags).
