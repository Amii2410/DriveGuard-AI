"""Convert the three existing local YawDD recordings for private browser playback.

Outputs stay under ignored data/raw/ and are never imported into production.
Requires FFmpeg on PATH or the optional imageio-ffmpeg Python package.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEMO_NAMES = {
    "normal": "1-FemaleNoGlasses-Normal.avi",
    "yawning": "1-FemaleNoGlasses-Yawning.avi",
    "talking": "1-FemaleNoGlasses-Talking.avi",
}


def find_ffmpeg() -> str:
    binary = shutil.which("ffmpeg")
    if binary:
        return binary
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise SystemExit(
            "FFmpeg not found. Install it or run: python -m pip install imageio-ffmpeg"
        ) from exc


def prepare(source_dir: Path) -> None:
    sources = {name: source_dir / filename for name, filename in DEMO_NAMES.items()}
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise SystemExit("Missing local recordings:\n" + "\n".join(missing))
    ffmpeg = find_ffmpeg()
    out_dir = source_dir / "browser_demos"
    out_dir.mkdir(exist_ok=True)
    for name, source in sources.items():
        output = out_dir / f"{name}.mp4"
        if output.is_file() and output.stat().st_size > 0 and output.stat().st_mtime >= source.stat().st_mtime:
            print(f"{name}: already prepared")
            continue
        temporary = out_dir / f"{name}.tmp.mp4"
        try:
            subprocess.run(
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "libx264",
                 "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "24",
                 "-movflags", "+faststart", str(temporary)],
                check=True,
            )
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        print(f"{name}: prepared")
    print("Restart the local Vite server. The three clips will play directly in Browser AI.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/raw/yawdd")
    prepare(parser.parse_args().source_dir)
