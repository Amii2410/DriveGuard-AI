"""Export the existing local DriveEyeNet checkpoint, and verify ONNX logits.

The output is private by default. Do not publish it without license review.
Requires the project's PyTorch plus onnx and onnxruntime.
"""
from pathlib import Path
import argparse
import sys
import inspect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'checkpoints/eye_state/best_model.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'checkpoints/eye_state/browser_model.onnx')
    args = parser.parse_args()
    import torch
    import onnx
    import onnxruntime as ort
    from src.models.eye_state_classifier import DriveEyeNet
    if not args.checkpoint.is_file():
        parser.error(f'Checkpoint not found: {args.checkpoint}')
    model = DriveEyeNet().eval()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp.onnx')
    rng = torch.Generator().manual_seed(42)
    inputs = torch.rand(2, 3, 36, 60, generator=rng)
    try:
        export_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
        torch.onnx.export(model, inputs, str(temporary), input_names=['eyes'], output_names=['logits'], opset_version=17, dynamic_axes={'eyes': {0: 'batch'}, 'logits': {0: 'batch'}}, **export_options)
        onnx.checker.check_model(str(temporary))
        session = ort.InferenceSession(str(temporary), providers=['CPUExecutionProvider'])
        max_error = 0.0
        for size in (1, 2):
            for _ in range(5):
                x = torch.rand(size, 3, 36, 60, generator=rng)
                with torch.inference_mode():
                    expected = model(x).numpy()
                actual = session.run(['logits'], {'eyes': x.numpy()})[0]
                import numpy as np
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
                max_error = max(max_error, float(np.abs(actual - expected).max()))
        temporary.replace(args.output)
        print(f'ONNX logit parity passed (max absolute error {max_error:.8g}). Saved private model: {args.output}')
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
