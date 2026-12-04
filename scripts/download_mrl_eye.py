"""Reproducible Download and Verification Utility for the MRL Eye Dataset.

Official Dataset Details:
    Name: MRL Eye Dataset (Media Research Lab, VŠB - Technical University of Ostrava)
    Official URL: http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip
    Author: Radovan Fusek (ISVC 2018)
    Scale: 84,898 infrared eye images across 37 subjects (~328 MB compressed)
    License: Non-commercial academic research & benchmarking

Usage:
    python scripts/download_mrl_eye.py --check-only
    python scripts/download_mrl_eye.py --dest data/raw/mrl_eye
"""

import argparse
from pathlib import Path
import sys
import urllib.error
import urllib.request
import zipfile

# Ensure Windows cp1252 / cmd console safety
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

OFFICIAL_MRL_URL = "http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
EXPECTED_ARCHIVE_NAME = "mrlEyes_2018_01.zip"
APPROX_SIZE_MB = 328.2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DriveGuard AI -- MRL Eye Dataset Download & Verification Utility",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dest",
        type=str,
        default="data/raw/mrl_eye",
        help="Target directory for downloaded and extracted dataset images.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check server availability, file existence, and license requirements without downloading.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=OFFICIAL_MRL_URL,
        help="Source URL for the dataset zip archive.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=15,
        help="Network connection timeout in seconds.",
    )
    return parser.parse_args()


def check_server_status(url: str, timeout: int = 15) -> dict:
    """Probes the official dataset server to verify access availability."""
    result = {
        "url": url,
        "is_online": False,
        "status_code": None,
        "content_length_bytes": None,
        "error_message": None,
    }

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DriveGuard-AI-Dataset-Validator/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result["is_online"] = True
            result["status_code"] = resp.status
            length = resp.headers.get("Content-Length")
            if length:
                result["content_length_bytes"] = int(length)
    except urllib.error.HTTPError as exc:
        result["status_code"] = exc.code
        result["error_message"] = f"HTTP Error {exc.code}: {exc.reason}"
    except urllib.error.URLError as exc:
        result["error_message"] = f"Network Connection Failed: {exc.reason}"
    except Exception as exc:
        result["error_message"] = f"Unexpected Error: {exc}"

    return result


def main() -> None:
    args = parse_args()
    dest_path = Path(args.dest)

    print("=" * 76)
    print("  DriveGuard AI -- MRL Eye Dataset Acquisition & Verification Assessment")
    print("=" * 76)
    print(f"  Target Destination: {dest_path.resolve()}")
    print(f"  Official Source:    {args.url}")
    print(f"  Expected Scale:     ~84,898 images across 37 subjects (~{APPROX_SIZE_MB} MB archive)")
    print(f"  License Scope:      Non-Commercial Academic Research (Attribution: Fusek 2018)")
    print("-" * 76)

    # 1. Check local presence
    existing_pngs = list(dest_path.glob("**/*.png")) if dest_path.is_dir() else []
    existing_zip = dest_path / EXPECTED_ARCHIVE_NAME
    if existing_pngs:
        print(f"  [FOUND] Dataset images already exist locally: {len(existing_pngs)} PNG files found in {dest_path}.")
        print("          Skipping download to avoid duplicate data storage.")
        print("=" * 76)
        sys.exit(0)
    elif existing_zip.is_file():
        print(f"  [FOUND] Dataset archive already exists locally: {existing_zip} ({existing_zip.stat().st_size / 1024 / 1024:.1f} MB).")
        print("          Proceeding to extraction check...")
    else:
        print("  [INFO] No local MRL Eye dataset files found in target destination.")

    # 2. Check remote server accessibility
    print(f"\n  Checking official repository connectivity (timeout={args.timeout}s)...")
    status = check_server_status(args.url, timeout=args.timeout)

    if status["is_online"]:
        size_str = (
            f"{status['content_length_bytes'] / 1024 / 1024:.1f} MB"
            if status["content_length_bytes"]
            else "Unknown size"
        )
        print(f"  [ONLINE] Official server is responsive. Archive size: {size_str}")
    else:
        print(f"  [OFFLINE / TIMEOUT] Official university repository is currently unreachable.")
        print(f"                      Details: {status['error_message']}")
        print("\n  BLOCKER ASSESSMENT:")
        print("  - The official university host (mrl.cs.vsb.cz) is not responding to HTTP/HTTPS requests.")
        print("  - Per project guidelines, no unauthorized third-party mirror should be scraped without approval.")
        print("  - Reproducible download command for when server is restored:")
        print(f"      python scripts/download_mrl_eye.py --dest {args.dest}")
        print("  - If an authorized offline copy of 'mrlEyes_2018_01.zip' is available, place it in:")
        print(f"      {dest_path.resolve() / EXPECTED_ARCHIVE_NAME}")
        print("    and rerun this script to extract and validate.")

    if args.check_only:
        print("\n  [CHECK-ONLY] Completed assessment without initiating download.")
        print("=" * 76)
        sys.exit(0 if status["is_online"] else 1)

    if not status["is_online"] and not existing_zip.is_file():
        print("\n  Download halted due to official server unavailability.")
        print("=" * 76)
        sys.exit(1)

    # 3. Download archive from remote server if online and not yet downloaded
    if status["is_online"] and not existing_zip.is_file():
        print(f"\n  Downloading {args.url} to {existing_zip}...")
        dest_path.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(
                args.url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DriveGuard-AI-Dataset-Validator/1.0"},
            )
            with urllib.request.urlopen(req, timeout=args.timeout) as response, open(existing_zip, "wb") as out_file:
                total_size = status.get("content_length_bytes") or 0
                downloaded = 0
                block_size = 1024 * 1024  # 1 MB blocks
                while True:
                    chunk = response.read(block_size)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = (downloaded / total_size) * 100
                        print(f"  Progress: {downloaded / 1024 / 1024:.1f}/{total_size / 1024 / 1024:.1f} MB ({pct:.1f}%)", end="\r")
            print(f"\n  [OK] Successfully downloaded {existing_zip.name} ({existing_zip.stat().st_size / 1024 / 1024:.1f} MB).")
        except Exception as exc:
            print(f"\n  [FAIL] Download failed: {exc}", file=sys.stderr)
            if existing_zip.exists():
                existing_zip.unlink(missing_ok=True)
            sys.exit(1)

    # 4. Extract existing archive if available
    if existing_zip.is_file():
        print(f"\n  Extracting {existing_zip.name} to {dest_path}...")
        try:
            dest_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(existing_zip, "r") as zf:
                bad_file = zf.testzip()
                if bad_file is not None:
                    raise zipfile.BadZipFile(f"Corrupted file detected in archive: {bad_file}")
                zf.extractall(dest_path)
            extracted_pngs = list(dest_path.glob("**/*.png"))
            print(f"  [OK] Successfully extracted {len(extracted_pngs)} PNG images.")
        except Exception as exc:
            print(f"  [FAIL] Failed to extract archive: {exc}", file=sys.stderr)
            sys.exit(1)

    print("=" * 76)


if __name__ == "__main__":
    main()
