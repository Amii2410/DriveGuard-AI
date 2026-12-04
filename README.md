<div align="center">

# 🚘 DriveGuard AI

### Real-time driver vigilance. Private by design.

A computer vision system that monitors signs of drowsiness and distraction using a webcam or recorded video, with all video processing performed on your device.

[![Live Website](https://img.shields.io/badge/DRIVEGUARD_AI-LIVE_WEBSITE-0D9488?style=for-the-badge&logo=vercel&logoColor=white)](https://driveguard-ai-ten.vercel.app)

**[🌐 Visit Live Website](https://driveguard-ai-ten.vercel.app)** · **[📂 View Source Code](https://github.com/Amii2410/DriveGuard-AI)**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0097A7?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-0EA5E9?style=flat-square&logo=tailwindcss&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)

![WebAssembly](https://img.shields.io/badge/WebAssembly-654FF0?style=flat-square&logo=webassembly&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)
![IndexedDB](https://img.shields.io/badge/IndexedDB-334155?style=flat-square)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=flat-square&logo=vercel&logoColor=white)

</div>

![DriveGuard AI cockpit with camera viewport, risk assessment and driver activity](docs/images/dashboard.png)

<div align="center"><sub>DriveGuard cockpit · Local test session</sub></div>

## ✨ Overview

DriveGuard AI explores how lightweight computer vision can help identify fatigue-related behaviour in real time. It combines facial landmarks, biometric measurements and time-based decision rules to distinguish brief movements from sustained signs of risk. A separate trained eye-state CNN complements the core engine in passive audit mode.

The deployed application runs directly in the browser. No API key, paid AI service or Python installation is required to try it.

## 🚗 Experience DriveGuard AI

**[🌐 Open the Live Website](https://driveguard-ai-ten.vercel.app)**

Choose how you want to test the system:

- 📷 **Webcam** — grant camera permission and start monitoring.
- 🎬 **Normal / Yawning / Talking Clip** — select a video from your device (MP4 or WebM) when prompted.
- 📁 **Eval Archive** — explore recorded benchmark summaries separately from live monitoring.

> 🔒 Your camera footage and selected videos remain on your device.

## ⚡ Key Features

- 📷 **Live driver vision:** facial landmark overlays, camera preview and video analysis.
- 👁️ **Fatigue and distraction indicators:** eye closure (EAR), yawning (MAR), PERCLOS, calibrated 3D head orientation and face visibility.
- 🚨 **Temporal risk assessment:** Normal, Warning and High Risk states with configurable thresholds, sustained-event detection and audio alerts.
- 📊 **Interactive cockpit:** six real-time charts, risk gauge, event timeline, processing speed and driver activity.
- 📈 **Session analytics:** local session history, alert breakdowns and CSV export.
- 🧠 **DriveEyeNet:** a lightweight, trained eye-state CNN with passive shadow-mode predictions in the local Python pipeline.

![Six telemetry graphs showing EAR, MAR, PERCLOS, head pose, FPS and risk transitions](docs/images/telemetry.png)

## ⚙️ How It Works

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

## 🎯 Model & Evaluation

**DriveEyeNet** was trained on 150,618 RT-BENE eye crops from 12 subjects and evaluated on 64,082 crops from four separate subjects (official Fold 3 validation split).

| Closed-eye recall | Open-eye specificity | ROC-AUC | Parameters |
| :---: | :---: | :---: | :---: |
| **93.36%** | **94.75%** | **0.9888** | **104,105** |

The selected checkpoint achieved **94.67% validation accuracy** and **2.32 ms CPU inference latency** in the reported benchmark.

The temporal engine was also evaluated on 1,366 frames across three YawDD clips. It detected 74 yawn frames with no reported false yawn detections in the normal and talking clips. Browser-to-Python parity tests additionally check the geometry and risk-state calculations.

**Explore the results:**

[📄 Model evaluation](reports/rt_bene_model_evaluation.md) · [📈 Training curves](reports/eye_state_training_curves.png) · [📊 Temporal evaluation](reports/yawdd_temporal_evaluation.md) · [🔍 CNN disagreement audit](reports/milestone_8_yawdd_disagreement_audit.md)

> These are validation and limited benchmark results, not independent end-to-end safety accuracy. YawDD does not provide ground truth for eye closure or gaze distraction.

## 👨🏻‍💻 Tech Stack

| Layer | Technologies |
| --- | --- |
| Computer vision & ML | MediaPipe, OpenCV, PyTorch, NumPy |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Browser inference | MediaPipe Tasks Vision, WebAssembly, ONNX Runtime Web (private model support) |
| Backend | Python, FastAPI, Uvicorn, WebSockets, MJPEG |
| Storage & deployment | IndexedDB, SQLite, Vercel |

## 🚀 Run Locally

**Browser AI** — requires Node.js and npm:

```bash
git clone https://github.com/Amii2410/DriveGuard-AI.git
cd DriveGuard-AI/frontend
npm ci
npm run dev
```

**[💻 Open Local Dashboard](http://127.0.0.1:5173)**

For the full FastAPI pipeline, original benchmark playback and local CNN, see the **[🐍 Local Python Setup Guide](docs/local-python.md)**.

## 📚 Acknowledgements

- **RT-BENE** — Cortacero, Fischer & Demiris, ICCV Workshops 2019 ([dataset](https://zenodo.org/records/3685316)).
- **YawDD** — Abtahi et al., ACM MMSys 2014.
- **MediaPipe** — Google, for facial landmark detection.

Research datasets and private trained weights are not distributed with this repository. Third-party assets retain their own terms.

> ⚠️ **Research prototype:** DriveGuard AI is not a certified driver-assistance system. Accuracy can degrade with poor lighting, occlusion and camera position. It must not be relied on for driving safety.

---

<div align="center">

**🛡️ Smarter monitoring. Safer awareness. Privacy at the edge.**

[![Explore DriveGuard AI](https://img.shields.io/badge/EXPLORE-LIVE_WEBSITE-0D9488?style=for-the-badge&logo=vercel&logoColor=white)](https://driveguard-ai-ten.vercel.app)

**[🌐 Live Website](https://driveguard-ai-ten.vercel.app)** · **[⭐ GitHub Repository](https://github.com/Amii2410/DriveGuard-AI)**

<sub>Designed and developed as an AI/ML portfolio project.</sub>

</div>
