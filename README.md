# DriveGuard AI — Edge Computer Vision Driver Vigilance Monitor

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-007ACC?style=flat-square)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg?style=flat-square)](LICENSE)

> **Live Frontend Demo (Static Archive Preview):** `https://your-driveguard-demo.vercel.app` *(placeholder — deploy `frontend/` to Vercel with `VITE_DEMO_MODE=true`; live webcam inference runs locally via FastAPI)*

**DriveGuard AI** is a local-first, edge-compute Driver Monitoring System (DMS) designed to detect drowsiness, sustained eye closure, fatigue yawning, and head distraction in real time on consumer CPUs with **₹0 cloud or API cost**.

It combines **MediaPipe FaceMesh (468 3D landmarks)**, a deterministic **TemporalRiskEngine**, and a passive **DriveEyeNet CNN (Shadow Mode)**, streaming MJPEG video and WebSocket telemetry from a **FastAPI** backend to a **React 18 + TypeScript + Tailwind CSS** cockpit and analytics interface.

---

## Key Features

- **100% Local Edge Inference:** Runs live on consumer CPUs (`Device 0` webcam or recorded `.avi`/`.mp4` benchmark clips) with zero external network calls or cloud inference costs.
- **Multi-Cue Deterministic Vigilance Engine:**
  - **Eye Aspect Ratio (EAR):** Bilateral 6-point EAR monitoring blinking vs. sustained eye closure.
  - **Mouth Aspect Ratio (MAR):** Outer-lip MAR filtering conversational speech from sustained yawning.
  - **Sliding-Window PERCLOS:** 10.0-second time-bounded percentage of eyelid closure (`>= 90` valid samples warmup).
  - **3D Head Pose Estimation:** OpenCV `solvePnP` (`SOLVEPNP_SQPNP`) tracking pitch, yaw, and roll against an initial 3.0-second neutral calibration baseline.
- **DriveEyeNet Shadow Mode:** Runs a lightweight `104,105`-parameter CNN passively on cropped `(60 × 36)` eye patches to log appearance-vs-geometry concordance without overriding deterministic safety rules.
- **Real-Time Cockpit & Interactive Telemetry:**
  - Multipart MJPEG live stream (`/api/stream/live`) with optional landmark overlay toggle.
  - Latest-value WebSocket telemetry (`/ws/telemetry/{session_id}`) driving 6 interactive SVG charts (EAR, MAR, dual-threshold PERCLOS, 3-axis Head Pose, FPS, and Risk State Timeline) plus Web Audio warning/high-risk chimes.
- **Persistent SQLite Analytics (`WAL` mode):**
  - Stores non-PII session aggregates, per-state dwell durations (`normal_seconds`, `warning_seconds`, `high_risk_seconds`), and transition logs in `data/driveguard.db`.
  - Includes date-range/source/status/search filters, non-destructive sub-second probe filtering, visual SVG trend charts, expandable session timelines, and CSV export.
- **Public Evaluation Demo Mode:** Hosted Vercel frontend builds (`VITE_DEMO_MODE=true`) showcase genuine recorded YawDD evaluation archives cleanly without fabricating live webcam telemetry.

---

## System Architecture

```mermaid
flowchart LR
    Ingest["Video Ingestion (Webcam Device 0 / Recorded Video)"] --> Mesh["MediaPipe FaceMesh (468 Landmarks)"]
    Mesh --> Metrics["Geometric Metrics (EAR, MAR, solvePnP Head Pose)"]
    Mesh --> Crops["Eye Cropper (60x36 RGB)"]
    Metrics --> Engine["TemporalRiskEngine (10s PERCLOS, Calibration, FSM Rules)"]
    Crops --> CNN["DriveEyeNet Shadow Mode (104,105 Params, Passive Audit)"]
    Engine --> API["FastAPI Gateway (/api/stream/live MJPEG + /ws/telemetry WS)"]
    CNN --> API
    Engine --> DB["SQLite WAL Persistence (data/driveguard.db)"]
    API --> UI["React 18 Cockpit & Analytics UI"]
    DB --> UI
```

---

## Technology Stack

- **Computer Vision & Deep Learning:** Python 3.11, MediaPipe `0.10.14`, OpenCV `>=4.8`, PyTorch `>=2.2`, ONNX Runtime `>=1.17`, NumPy `1.26.4`, SciPy `>=1.11`
- **Backend & Persistence:** FastAPI `>=0.110`, Uvicorn, Starlette WebSockets, Pydantic `>=2.6`, PyYAML, SQLite (WAL mode)
- **Frontend & Visualization:** React `18.3`, TypeScript `5.6`, Vite `5.4`, Tailwind CSS `3.4`, Lucide React, Web Audio API, custom responsive SVG charts

---

## Canonical Risk Rules (`configs/default_config.yaml` & `TemporalEngineConfig`)

| Cue | Threshold / Window | Escalation Rule | Authoritative Risk State |
| :--- | :--- | :--- | :--- |
| **Sustained Eye Closure** | `EAR < 0.250` | Continuous closure `>= 0.50s` (`15` frames @ 30 FPS) | `HIGH_RISK` (`sustained_eye_closure`) |
| **Yawning** | `MAR >= 0.600` | Continuous mouth opening `>= 0.667s` (`20` frames @ 30 FPS) | `WARNING` (`yawning`) |
| **PERCLOS** | `10.0s` sliding window (`min_valid_samples: 90`) | `>= 15%` -> `WARNING`; `>= 30%` -> `HIGH_RISK` | `WARNING` / `HIGH_RISK` |
| **Head Pose Deviation** | `|Yaw| > 30.0°` or `|Pitch| > 25.0°` (calibrated `3.0s`) | `>= 0.50s` -> `WARNING`; `>= 1.00s` -> `HIGH_RISK` | `WARNING` / `HIGH_RISK` |
| **Face Visibility Loss** | Missing landmarks | `>= 1.50s` -> `WARNING`; `>= 3.00s` -> `HIGH_RISK` | `WARNING` / `HIGH_RISK` |

---

## Model Architecture & Validated Evaluation Results

### 1. DriveEyeNet Eye-State CNN (`src/models/eye_state_classifier.py`)
- **Architecture:** Custom 3-stage dual-`Conv2d` regularized CNN (NOT MobileNetV3) taking `(3, 36, 60)` RGB eye crops (`24 -> 48 -> 64` channels with BatchNorm, LeakyReLU, MaxPool2d, Global Average Pooling, and `64 -> 32 -> 1` classifier head). *(An optional ~10.8K-parameter depthwise-separable `MobileEyeNet` baseline is also included in code.)*
- **Footprint:** **104,105 parameters** (~406.7 KB FP32 tensor weights; ~1.28 MB checkpoint `.pt` with training metadata).
- **RT-BENE Evaluation (`reports/rt_bene_model_evaluation.md`):**
  - **Training Split:** Official Folds 0–2 (**12 subjects**, `150,618` binary eye crops).
  - **Validation Split:** Official **Fold 3** (**4 subjects**: `s000`, `s011`, `s015`, `s016`; `64,082` eye crops under natural ~5.3% blink prevalence). *Note: RT-BENE metadata has no separate held-out test split; these are official Fold 3 validation metrics at $\tau = 0.50$.*
  - **ROC-AUC:** `0.9888` | **PR-AUC:** `0.8883`
  - **Closed-Eye Recall:** `93.36%` | **Open-Eye Specificity:** `94.75%` | **Validation Accuracy:** `94.67%`
  - **Mean CPU Inference Latency:** `2.32 ms` (batch size 1, AMD Zen 3 CPU)

### 2. Full-Video YawDD Evaluation (`1,366` frames across 3 sequences)
- **Temporal Yawn Discrimination (`reports/yawdd_temporal_evaluation.json`):** `0` false yawn frames across `1-FemaleNoGlasses-Normal.avi` (419 frames) and `1-FemaleNoGlasses-Talking.avi` (560 frames); `74` detected yawn frames (`0` false positives) on `1-FemaleNoGlasses-Yawning.avi` (387 frames). *(YawDD lacks ground-truth annotations for blinks/microsleep/head pose; non-yawn transitions also reflect eye/head rules.)*
- **Shadow Mode Concordance (`reports/milestone_8_yawdd_disagreement_summary.json`):** `100%` face and bilateral eye landmark detection; `87.99%` strict EAR-CNN agreement (`87.77%` open, `0.22%` closed), `9.44%` disagreement, `2.56%` uncertain CNN predictions; `3.43 ms` mean Shadow CNN latency and `11.35 ms` total frame latency (`~88.1 FPS` offline throughput).

---

## Installation & Local Launch

### Prerequisites
- Python **3.11.x** (64-bit)
- Node.js **18+** & npm
- Optional: UVC webcam on Device `0` (or recorded `.avi`/`.mp4` video)

### 1. Backend Setup
```bash
git clone https://github.com/your-username/DriveGuard-AI.git
cd DriveGuard-AI

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Frontend Setup
```bash
cd frontend
npm install
npm run build
cd ..
```

### 3. Run Locally
**Terminal 1 — FastAPI Edge Backend (`http://127.0.0.1:8000`):**
```bash
.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Vite Frontend (`http://127.0.0.1:5173`):**
```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

### 4. Automated Verification
Unit and integration tests isolate SQLite persistence automatically into temporary directories via `tests/conftest.py` (never writing to `data/driveguard.db`).
```bash
# Run core 230 unit & integration tests (skips multi-hour full-dataset image scans)
.venv\Scripts\python.exe -m pytest tests/ --ignore=tests/test_rt_bene_dataset.py --ignore=tests/test_mrl_eye_dataset.py -q

# Frontend TypeScript & production build check
cd frontend && npm run build
```

---

## Vercel Frontend Deployment (Public Evaluation Demo Mode)

Vercel deploys the static Vite frontend (`frontend/` root directory, configured in `frontend/vercel.json`) at ₹0 cost. Because live webcam capture and Python CV inference run on local hardware, hosted previews should set:

```env
VITE_DEMO_MODE=true
```

In Public Demo Mode, the UI displays an explicit archive banner and serves genuine recorded aggregate metrics and discrete transition logs derived from our YawDD benchmark evaluation (`reports/yawdd_temporal_evaluation.json`, attribution: Abtahi et al., *ACM MMSys 2014*) without redistributing any video frames or fabricating live webcam telemetry.

---

## Dataset Acknowledgments & Licensing

- **Source Code:** Licensed under the **[MIT License](LICENSE)** (dependencies use permissive MIT, BSD-3-Clause, Apache-2.0, and ISC licenses).
- **Datasets (Excluded from Repository via `.gitignore`):**
  - **RT-BENE** ([Zenodo 3685316](https://zenodo.org/records/3685316)): K. Cortacero, T. Fischer, Y. Demiris, *ICCV Workshops 2019* — **CC BY-NC-SA 4.0** (Non-Commercial ShareAlike).
  - **YawDD**: S. Abtahi, M. Omidyeganeh, S. Shirmohammadi, B. Hariri, *ACM MMSys 2014* — Non-commercial academic research use; original videos are not redistributed.
  - **MRL Eye Dataset**: Non-commercial academic research use.
- **Trained Weights Distribution Policy (`checkpoints/eye_state/best_model.pt`):**
  - Because `DriveEyeNet` was trained on **RT-BENE (CC BY-NC-SA 4.0)**, the trained checkpoint (`1.28 MB`, SHA-256 `09656882cb5f0733bdc0bb7444981e7679cd22fa5ed8ecbf756646fc91d4d4fd`) carries **CC BY-NC-SA 4.0** ShareAlike non-commercial restrictions and is excluded from the MIT Git source tree.
  - **Recommended Distribution:** Attach `best_model.pt` as a separate **GitHub Release** asset explicitly labeled **CC BY-NC-SA 4.0** with its SHA-256 checksum, or regenerate locally using `scripts/download_rt_bene.py` and `scripts/train_eye_state.py`. Core MediaPipe + `TemporalRiskEngine` monitoring works without the optional Shadow CNN weights.

---

## Known Limitations

1. **Lighting & Occlusions:** Low cabin illumination or opaque/reflective sunglasses degrade MediaPipe ocular landmarks and trigger face/eye visibility warnings unless IR illumination is used.
2. **Validation Scope:** RT-BENE Fold 3 metrics reflect cropped eye images rather than unconstrained driving video, and YawDD labels cover only mouth actions (`Normal`, `Talking`, `Yawning`).
3. **No Hardware Actuation / No Clinical Diagnosis:** PERCLOS and EAR are physiological surrogates, not medical diagnoses; DriveEyeNet runs strictly in passive Shadow Mode, and ESP32 hardware alerts are simulated via protocol logs.
4. **Local Backend Requirement:** Live webcam monitoring and SQLite persistence require running FastAPI locally; Vercel hosts the frontend UI and static recorded evaluation demo only.
