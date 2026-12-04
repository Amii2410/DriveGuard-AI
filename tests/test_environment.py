"""Environment & Dependency Sanity Verification Suite for DriveGuard AI.

Verifies that all core computer vision, deep learning, and geometry
libraries are properly installed and have their C++ binaries correctly linked.
"""

import sys
import unittest


class TestEnvironmentIntegrity(unittest.TestCase):
    """Test suite verifying installation integrity and binary linkages."""

    def test_01_python_version(self):
        """Ensure active Python is within supported 3.11 range."""
        major, minor = sys.version_info.major, sys.version_info.minor
        self.assertEqual(
            (major, minor),
            (3, 11),
            f"Expected Python 3.11.x, detected Python {major}.{minor}.{sys.version_info.micro}",
        )

    def test_02_numpy_abi_version(self):
        """Verify NumPy is strictly <2.0.0 to guarantee MediaPipe & PyTorch ABI stability."""
        import numpy as np

        major_version = int(np.__version__.split(".")[0])
        self.assertLess(
            major_version,
            2,
            f"NumPy {np.__version__} detected. NumPy 2.x breaks MediaPipe C-extensions on Windows.",
        )

    def test_03_opencv_runtime(self):
        """Verify OpenCV (cv2) loads and can perform a basic matrix operation."""
        import cv2
        import numpy as np

        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        gray_frame = cv2.cvtColor(dummy_frame, cv2.COLOR_BGR2GRAY)
        self.assertEqual(gray_frame.shape, (100, 100))

    def test_04_mediapipe_facemesh(self):
        """Verify MediaPipe FaceMesh engine initializes without missing C++ DLLs."""
        import mediapipe as mp

        mp_face_mesh = mp.solutions.face_mesh
        with mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        ) as face_mesh:
            self.assertIsNotNone(face_mesh)

    def test_05_pytorch_cpu_tensor(self):
        """Verify PyTorch runtime initializes and can perform basic tensor math on CPU."""
        import torch

        x = torch.tensor([1.0, 2.0, 3.0])
        y = torch.tensor([4.0, 5.0, 6.0])
        z = x + y
        self.assertEqual(z.tolist(), [5.0, 7.0, 9.0])
        self.assertFalse(torch.cuda.is_available(), "CUDA unexpectedly found on integrated GPU.")

    def test_06_onnxruntime_cpu_provider(self):
        """Verify ONNX Runtime is installed and CPU provider is available."""
        import onnxruntime as ort

        providers = ort.get_available_providers()
        self.assertIn(
            "CPUExecutionProvider",
            providers,
            f"CPUExecutionProvider missing from available providers: {providers}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
