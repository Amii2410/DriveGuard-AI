<div align="center">

# DriveGuard AI
### Edge & In-Browser Computer Vision Driver Vigilance System

[![Live Demo](https://img.shields.io/badge/Live%20App-driveguard--ai--ten.vercel.app-14b8a6?style=for-the-badge&logo=vercel&logoColor=white)](https://driveguard-ai-ten.vercel.app)
[![GitHub](https://img.shields.io/badge/GitHub-Amii2410%2FDriveGuard--AI-0f172a?style=for-the-badge&logo=github)](https://github.com/Amii2410/DriveGuard-AI)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-38bdf8?style=for-the-badge)](LICENSE)
[![Budget: ₹0](https://img.shields.io/badge/Cloud%20Cost-%E2%82%B90%20Edge%20%2F%20WASM-10b981?style=for-the-badge)](https://driveguard-ai-ten.vercel.app)

*Real-time drowsiness, eye closure, yawning, and 3D head-distraction monitoring running directly in your browser (MediaPipe WASM) or locally on Python/FastAPI — zero cloud video uploads, zero API fees.*

</div>

---

## Live Application & Execution Modes

**Production Website:** **https://driveguard-ai-ten.vercel.app**

DriveGuard AI supports **three cleanly separated execution modes** from one unified React cockpit:

| Mode | Where It Runs | Key Capabilities |
| :--- | :--- | :--- |
| **Browser AI *(Default Mode)*** | Visitor's Browser (WebAssembly / WebGL) | Live webcam and recorded video monitoring via **MediaPipe Tasks Vision Face Landmarker**, TypeScript **EAR / MAR / 10s PERCLOS / 3D Head Pose / 3s Calibration / TemporalRiskEngine**, interactive live charts, Web Audio chimes, and local **IndexedDB** session analytics. Zero server uploads. |
| **Local Python Edge Engine** | `127.0.0.1:8000` (FastAPI + PyTorch) | Full Python pipeline (`FaceMesh`, OpenCV `SOLVEPNP_SQPNP`, MJPEG stream, WebSocket telemetry), recorded YawDD benchmark playback, SQLite `WAL` persistence, and **DriveEyeNet CNN Shadow Mode** (`best_model.pt`). |
| **Recorded Evaluation Archive** | Static Browser Data | Inspect genuine recorded evaluation aggregates and transition logs from our YawDD benchmark ([temporal evaluation](reports/yawdd_temporal_evaluation.json)) without fabricating live camera telemetry. |

> **Browser Shadow CNN Notice:** Browser AI uses geometric `TemporalRiskEngine` monitoring by default. Optional ONNX DriveEyeNet inference is passive only; the original PyTorch checkpoint stays private. RT-BENE has a CC BY-NC-SA 4.0 license, so evaluate the rights and applicable terms separately before publishing derived weights. The MIT source license does not override third-party asset licenses.

---

## Key Features

- **Browser-Side Computer Vision (`@mediapipe/tasks-vision`):** Self-hosted Apache-2.0 WASM runtime and `face_landmarker.task` run directly on the user's webcam stream with canvas landmark overlays, fullscreen mode, camera permission handling, and automatic hardware release.
- **Mathematically Verified TS ↔ Python Parity:** Pure TypeScript ports of EAR, MAR, 6-point Levenberg-Marquardt PnP + RQ Euler head-pose estimation (`<= 0.000001°` parity vs OpenCV `solvePnP`), 3s median baseline calibration, and `TemporalRiskEngine` verified against Python reference trajectories ([`tests/test_browser_parity.py`](tests/test_browser_parity.py)).
- **Interactive Telemetry & Visual Analytics:** Six live SVG time-series charts (EAR, MAR, dual-threshold PERCLOS, Pitch/Yaw/Roll, FPS, Risk State Timeline), risk safety arc, searchable/sortable session history, trigger-reason breakdowns, and CSV export backed by IndexedDB (browser) or SQLite (local Python).
- **Privacy by Architecture:** Raw webcam frames never leave the user's device and are never saved to disk or IndexedDB.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Browser["Browser Client (Vercel / React 18 + TypeScript)"]
        Cam["getUserMedia Webcam"] --> MP["MediaPipe Face Landmarker WASM (478 Landmarks)"]
        MP --> Metrics["TS Geometry & PnP Head Pose + 3s Calibrator"]
        Metrics --> Engine["TS TemporalRiskEngine (EAR, MAR, 10s PERCLOS, FSM)"]
        Engine --> UI["Cockpit HUD, Live SVG Charts & Web Audio"]
        Engine --> IDB["IndexedDB Local Analytics Store"]
    end

    subgraph LocalPython["Optional Local Python Edge Backend (127.0.0.1:8000)"]
        PyCam["OpenCV Webcam / Recorded Video"] --> PyMesh["MediaPipe FaceMesh + DriveEyeNet Shadow CNN"]
        PyMesh --> PyEngine["Python TemporalRiskEngine"]
        PyEngine --> Gateway["FastAPI MJPEG + WebSocket Telemetry"]
        PyEngine --> SQLite["SQLite WAL Persistence (data/driveguard.db)"]
        Gateway --> UI
    end
```

---

## Canonical Detection Rules ([`configs/default_config.yaml`](configs/default_config.yaml))

| Indicator | Threshold | Duration / Window | Escalation State |
| :--- | :--- | :--- | :--- |
| **Sustained Eye Closure** | `EAR < 0.250` | `>= 0.50s` (`15` frames @ 30 FPS) | `HIGH_RISK` |
| **Sustained Yawning** | `MAR >= 0.600` | `>= 0.667s` (`20` frames @ 30 FPS) | `WARNING` |
| **Sliding-Window PERCLOS** | `10.0s` window (`>= 90` valid samples) | `>= 15%` / `>= 30%` | `WARNING` / `HIGH_RISK` |
| **Head Pose Deviation** | `\|Yaw\| > 30.0°` or `\|Pitch\| > 25.0°` (3s calibrated) | `>= 0.50s` / `>= 1.00s` | `WARNING` / `HIGH_RISK` |
| **Face Visibility Loss** | Undetected landmarks | `>= 1.50s` / `>= 3.00s` | `WARNING` / `HIGH_RISK` |

---

## Validated Evaluation Results

All benchmark reports are stored under `reports/`:

- **DriveEyeNet Eye-State CNN ([`reports/rt_bene_model_evaluation.md`](reports/rt_bene_model_evaluation.md)):** Custom 3-stage dual-`Conv2d` CNN (`104,105` params, `406.7 KB` FP32) trained on RT-BENE Folds 0–2 (12 subjects, `150,618` crops) and evaluated on the **Official Fold 3 validation split** (4 subjects: `s000`, `s011`, `s015`, `s016`; `64,082` crops at $\tau = 0.50$):
  - **ROC-AUC:** `0.9888` | **PR-AUC:** `0.8883` | **Closed Recall:** `93.36%` | **Open Specificity:** `94.75%` | **CPU Latency:** `2.32 ms`
- **YawDD Full-Video Evaluation ([`reports/yawdd_temporal_evaluation.md`](reports/yawdd_temporal_evaluation.md), [`reports/milestone_8_yawdd_disagreement_audit.md`](reports/milestone_8_yawdd_disagreement_audit.md)):** Across `1,366` frames (`Normal`, `Talking`, `Yawning`): `0` false yawn alerts during speech/normal driving, `74` detected yawn frames (`0` false positives), `100%` landmark tracking stability, `87.99%` strict EAR–CNN agreement (`9.44%` disagreement, `2.56%` uncertain), and `11.35 ms` mean Python CPU frame latency.

---

## Technology Stack

- **Browser AI & UI:** React 18, TypeScript 5.6, `@mediapipe/tasks-vision` (WASM + WebGL), Vite 5.4, Tailwind CSS 3.4, Lucide React, IndexedDB, Web Audio API
- **Python Edge Backend:** Python 3.11, FastAPI, Uvicorn, MediaPipe `0.10.14`, OpenCV, PyTorch, NumPy `1.26.4`, SciPy, SQLite (WAL)

---

## Local Installation & Running

### Frontend Only (Browser AI Mode)

The browser cockpit supports webcam, Normal Clip, Yawning Clip, and Talking Clip. When an approved demo is unavailable, Start Monitoring opens a local MP4/WebM picker; the selected file stays on the visitor's device and is analyzed by the same browser engine. To make one-click demos available to every visitor, add your own or permission-cleared `normal.mp4`, `yawning.mp4`, and `talking.mp4` under `frontend/src/assets/demos/` before building. Video files are ignored by Git by default; explicitly stage only those three approved assets if publishing them. Do not publish restricted dataset footage. Python is optional for Browser AI; Local Python mode still provides the original local benchmark files and CNN.

**Built-in hosted demos:** The Normal, Yawning and Talking clips are AI-generated animations of a fictional driver, visibly labeled `SYNTHETIC DEMO`. They illustrate the actual browser inspection workflow; they are not real driver recordings, independent test data, or evidence of detection accuracy. The original YawDD recordings remain private and take priority in local development when available. Webcam input is real-time.

**Public one-click demos:** With three independently permission-cleared recordings, run `python scripts/prepare_public_browser_demos.py --normal path/to/normal.mp4 --yawning path/to/yawning.mp4 --talking path/to/talking.mp4 --confirm-public-permission`. The script converts and strips audio/metadata; review the outputs before explicitly staging them. Public clips are illustrative demo recordings, not YawDD benchmark ground truth.

**Optional private browser CNN:** Install `onnx` and `onnxruntime` into your existing Python environment, then run `python scripts/export_browser_eye_model.py`. The script checks PyTorch/ONNX logit parity and saves an ignored checkpoint. Restart Vite to use it. Browser preprocessing is approximate and runtime validation on real footage is still necessary. Local Python continues to use its original trained model. A separately cleared, compatible ONNX model may be placed at `frontend/src/assets/models/drive_eye_net.onnx` for a public build only after rights verification.

**Private local demo playback (no Python server):** run `python scripts/prepare_local_browser_demos.py` once from the repository root (requires FFmpeg or `imageio-ffmpeg`). Restart Vite. The original local YawDD videos are converted under ignored `data/raw/yawdd/browser_demos/` and are automatically available only in the loopback development server. These files are not bundled in a production build. Publish only independently permission-cleared videos via the approved asset directory above.

```bash
git clone https://github.com/Amii2410/DriveGuard-AI.git
cd DriveGuard-AI/frontend
npm install
npm run dev
```

### Full Stack (Local Python Edge + Shadow CNN + SQLite)
```bash
# Terminal 1 — FastAPI Backend
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Vite Frontend
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

### Verification Commands
```bash
# Python-to-TypeScript CV parity + core backend/CV tests
.venv\Scripts\python.exe -m pytest tests/test_browser_parity.py tests/test_temporal_engine.py tests/test_session_history.py tests/test_e2e_workflow.py -q

# Frontend production build
cd frontend && npm run build
```

---

## Dataset Credits, Licensing & Limitations

- **Source Code:** **[MIT License](LICENSE)**
- **Browser Model Assets:** `@mediapipe/tasks-vision` & `face_landmarker.task` — **Apache-2.0** (Google MediaPipe)
- **Datasets (Excluded from Repo via `.gitignore`):**
  - **RT-BENE** ([Zenodo 3685316](https://zenodo.org/records/3685316)): K. Cortacero, T. Fischer, Y. Demiris, *ICCV Workshops 2019* — **CC BY-NC-SA 4.0**.
  - **YawDD**: S. Abtahi, M. Omidyeganeh, S. Shirmohammadi, B. Hariri, *ACM MMSys 2014* — Non-commercial academic research.
- **Known Limitations:** Extreme low light or opaque sunglasses degrade landmark accuracy; RT-BENE metrics reflect Fold 3 validation eye crops rather than unconstrained video; PERCLOS/EAR are physiological surrogate indicators (not medical diagnoses); live webcam access in Browser AI requires HTTPS (provided by Vercel) or `localhost`.
