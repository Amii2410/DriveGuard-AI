# 🐍 Local Python Setup

Use this mode for FastAPI streaming, local benchmark playback and DriveEyeNet shadow inference. The hosted Browser AI mode does not require Python.

From the repository root, using Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Keep the frontend running in a second terminal and select **Local Python** in the cockpit. API documentation is available at [🧩 Open API documentation](http://127.0.0.1:8000/docs).

Original benchmark playback and trained CNN inference require separately acquired datasets and compatible checkpoints. The [local demo preparation script](../scripts/prepare_local_browser_demos.py) and [ONNX export script](../scripts/export_browser_eye_model.py) are provided for private local use.

[← Back to DriveGuard AI](../README.md)
