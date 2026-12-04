<div align="center">

# DriveGuard AI

**Real-time driver vigilance monitoring, built for the edge.**

A privacy-first computer vision system that detects signs of drowsiness and distraction from a webcam or recorded video — without sending footage to a cloud server.

[![Live Demo](https://img.shields.io/badge/Launch%20Live%20Demo-0D9488?style=for-the-badge&logo=vercel&logoColor=white)](https://driveguard-ai-ten.vercel.app)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)

</div>

![DriveGuard AI cockpit with camera viewport, risk assessment and driver activity](docs/images/dashboard.png)

<div align="center"><sub>DriveGuard cockpit · Local test session</sub></div>

## Overview

DriveGuard AI explores how lightweight computer vision can help identify fatigue-related behaviour in real time. It combines facial landmarks, biometric measurements and time-based decision rules to distinguish brief movements from sustained signs of risk. A separate trained eye-state CNN complements the core engine in passive audit mode.

The deployed application runs directly in the browser. No API key, paid AI service or Python installation is required to try it.

## Try it yourself

Open the **[live application](https://driveguard-ai-ten.vercel.app)** and choose a source:

- **Webcam** — grant camera permission and start monitoring.
- **Normal / Yawning / Talking Clip** — select a video from your device (MP4 or WebM) when prompted.
- **Eval Archive** — explore recorded benchmark summaries separately from live monitoring.

Your camera footage and selected videos remain on your device.

## Key features

- **Live driver vision:** facial landmark overlays, camera preview and video analysis.
- **Fatigue and distraction indicators:** eye closure (EAR), yawning (MAR), PERCLOS, calibrated 3D head orientation and face visibility.
- **Temporal risk assessment:** Normal, Warning and High Risk states with configurable thresholds, sustained-event detection and audio alerts.
- **Interactive cockpit:** six real-time charts, risk gauge, event timeline, processing speed and driver activity.
- **Session analytics:** local session history, alert breakdowns and CSV export.
- **DriveEyeNet:** a lightweight, trained eye-state CNN with passive shadow-mode predictions in the local Python pipeline.

![Six telemetry graphs showing EAR, MAR, PERCLOS, head pose, FPS and risk transitions](docs/images/telemetry.png)

## How it works

```mermaid
flowchart LR
    A["Camera / video"] --> B["Face landmarks"]
    B --> C["Biometric metrics"]
    C --> D["Risk engine"]
    D --> E["Alerts & dashboard"]
```

| Execution mode | Purpose |
| --- | --- |
| **Browser AI** | On-device MediaPipe WASM, TypeScript detection and IndexedDB history. Available on the hosted site. |
| **Local Python** | OpenCV, MediaPipe, FastAPI, MJPEG/WebSocket streaming, SQLite and optional DriveEyeNet inference. |
| **Eval Archive** | Historical YawDD evaluation results, not live telemetry. |

The CNN runs in shadow mode: its predictions do not override the deterministic risk engine. Detection rules are documented in [the configuration](configs/default_config.yaml).

## Model & evaluation

**DriveEyeNet** was trained on 150,618 RT-BENE eye crops from 12 subjects and evaluated on 64,082 crops from four separate subjects (official Fold 3 validation split).

| Closed-eye recall | Open-eye specificity | ROC-AUC | Parameters |
| :---: | :---: | :---: | :---: |
| **93.36%** | **94.75%** | **0.9888** | **104,105** |

The selected checkpoint achieved **94.67% validation accuracy** and **2.32 ms CPU inference latency** in the reported benchmark.

The temporal engine was also evaluated on 1,366 frames across three YawDD clips. It detected 74 yawn frames with no reported false yawn detections in the normal and talking clips. Browser-to-Python parity tests additionally check the geometry and risk-state calculations.

[Model evaluation](reports/rt_bene_model_evaluation.md) · [Training curves](reports/eye_state_training_curves.png) · [Temporal evaluation](reports/yawdd_temporal_evaluation.md) · [CNN disagreement audit](reports/milestone_8_yawdd_disagreement_audit.md)

> These are validation and limited benchmark results, not independent end-to-end safety accuracy. YawDD does not provide ground truth for eye closure or gaze distraction.

## Tech stack

| Layer | Technologies |
| --- | --- |
| Computer vision & ML | MediaPipe, OpenCV, PyTorch, NumPy |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Browser inference | MediaPipe Tasks Vision, WebAssembly |
| Backend | Python, FastAPI, WebSockets |
| Storage & deployment | IndexedDB, SQLite, Vercel |

## Run locally

**Browser AI** — requires Node.js and npm:

```bash
git clone https://github.com/Amii2410/DriveGuard-AI.git
cd DriveGuard-AI/frontend
npm ci
npm run dev
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173).

<details>
<summary><b>Optional: run the full Python backend (Windows)</b></summary>

From the repository root, using Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Keep the frontend running in a second terminal and select **Local Python** in the cockpit. API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

Original benchmark playback and trained CNN inference require separately acquired datasets and compatible checkpoints. The [local demo preparation script](scripts/prepare_local_browser_demos.py) and [ONNX export script](scripts/export_browser_eye_model.py) are provided for private local use.

</details>

## Acknowledgements & license

- **RT-BENE** — Cortacero, Fischer & Demiris, ICCV Workshops 2019 ([dataset](https://zenodo.org/records/3685316)).
- **YawDD** — Abtahi et al., ACM MMSys 2014.
- **MediaPipe** — Google, for facial landmark detection.

Source code is licensed under the [MIT License](LICENSE). Third-party assets retain their own terms; raw research footage and private trained weights are not included in the public repository.

DriveGuard AI is a research and portfolio project, not a certified driver-assistance system. Accuracy can degrade with poor lighting, occlusion and camera position. It must not be relied on for driving safety.

---

<div align="center">

**Built around a simple idea: smarter monitoring, with privacy at the edge.**

[Live application](https://driveguard-ai-ten.vercel.app) · [GitHub repository](https://github.com/Amii2410/DriveGuard-AI)

</div>
