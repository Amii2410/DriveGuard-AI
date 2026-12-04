"""Top-level execution launcher for DriveGuard AI Camera Stream Pipeline."""

from pathlib import Path
import sys

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline.camera_stream import main

if __name__ == "__main__":
    main()
