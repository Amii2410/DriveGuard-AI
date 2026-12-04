"""Verifies mathematical parity between Python CV/TemporalRiskEngine and TypeScript Browser AI port."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


def test_typescript_browser_cv_parity_matches_python_reference(tmp_path: Path) -> None:
    """Compiles TypeScript CV modules and asserts exact parity against Python reference vectors."""
    repo_root = Path(__file__).resolve().parent.parent
    fixture_file = repo_root / "tests" / "fixtures" / "cv_parity_vectors.json"
    parity_script = repo_root / "frontend" / "tests" / "verifyParity.mjs"
    scratch_dist = repo_root / "scratch" / "parity_dist"

    assert fixture_file.is_file(), f"Missing parity fixture file: {fixture_file}"
    assert parity_script.is_file(), f"Missing TypeScript parity verifier: {parity_script}"

    node_bin = shutil.which("node")
    npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
    if not node_bin or not npx_bin:
        pytest.skip("Node.js / npx not installed in current environment.")

    # Compile TS CV modules cleanly
    tsc_cmd = [
        npx_bin,
        "--prefix",
        str(repo_root / "frontend"),
        "tsc",
        "--target",
        "ES2022",
        "--module",
        "ESNext",
        "--moduleResolution",
        "bundler",
        "--outDir",
        str(scratch_dist),
        "--rootDir",
        str(repo_root / "frontend" / "src"),
        "--skipLibCheck",
        str(repo_root / "frontend" / "src" / "cv" / "metrics.ts"),
        str(repo_root / "frontend" / "src" / "cv" / "calibration.ts"),
        str(repo_root / "frontend" / "src" / "cv" / "temporalEngine.ts"),
        str(repo_root / "frontend" / "src" / "types" / "index.ts"),
    ]
    comp = subprocess.run(tsc_cmd, capture_output=True, text=True, timeout=30)
    assert comp.returncode == 0, f"TypeScript parity compilation failed:\n{comp.stdout}\n{comp.stderr}"

    run = subprocess.run([node_bin, str(parity_script)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, f"TypeScript parity assertion failed:\n{run.stdout}\n{run.stderr}"

    result = json.loads(run.stdout.strip().splitlines()[-1])
    assert result["status"] == "PASS"
    assert result["maxEarErr"] < 1e-9
    assert result["maxMarErr"] < 1e-9
    assert result["maxPoseDegErr"] < 0.25
    assert result["trajectoryFrames"] == 150
    assert result["transitionsMatched"] == 5
