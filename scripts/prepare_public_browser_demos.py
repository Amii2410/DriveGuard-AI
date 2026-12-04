"""Prepare three independently permission-cleared videos for one-click public demos.

Use only footage you own and have permission from everyone identifiable in it
to publish. Do not provide restricted research dataset recordings. No automatic
commit, push, or upload is performed. Audio is removed.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile
from prepare_local_browser_demos import find_ffmpeg

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('normal', 'yawning', 'talking'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--confirm-public-permission', action='store_true', required=True)
    args = parser.parse_args()
    sources = {name: getattr(args, name).resolve() for name in ('normal', 'yawning', 'talking')}
    for path in sources.values():
        if not path.is_file():
            parser.error(f'File not found: {path}')
        if (ROOT / 'data').resolve() in path.parents:
            parser.error('Dataset directories are not permitted as public demo sources.')
    if len(set(sources.values())) != 3:
        parser.error('Use three distinct recordings.')
    output = ROOT / 'frontend/src/assets/demos'
    output.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    with tempfile.TemporaryDirectory(dir=output) as td:
        temp = Path(td)
        for name, path in sources.items():
            subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
                            '-y', '-i', str(path), '-map', '0:v:0', '-an', '-map_metadata', '-1',
                            '-vf', "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,setsar=1",
                            '-c:v', 'libx264', '-preset', 'fast', '-crf', '24', '-pix_fmt',
                            'yuv420p', '-movflags', '+faststart', str(temp / f'{name}.mp4')],
                           check=True)
        for name in sources:
            (temp / f'{name}.mp4').replace(output / f'{name}.mp4')
    print('Three public demo files prepared. Review the clips before explicitly staging them.')
    print('No files have been uploaded or committed.')


if __name__ == '__main__':
    main()
