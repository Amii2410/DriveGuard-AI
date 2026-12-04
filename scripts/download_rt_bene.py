"""Reproducible Download and Checksum Verification Utility for RT-BENE Dataset.

Official Zenodo Record:
    Title: RT-BENE: A Dataset and Baselines for Real-Time Blink Estimation in Natural Environments
    Record URL: https://zenodo.org/records/3685316
    API Endpoint: https://zenodo.org/api/records/3685316
    License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
    DOI: 10.1109/ICCV.2019

Features:
    - Queries official Zenodo REST API for complete file metadata and official MD5 checksums.
    - Resumable, chunked streaming downloads using HTTP Range headers.
    - Checksum verification for 100% data integrity against official Zenodo hashes.
    - Extracts archives into data/raw/rt_bene while preserving original .tar archives and CSVs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import ssl
import sys
import tarfile
import time
from typing import Any, Dict, List, Optional
import urllib.error
import urllib.request

# Ensure UTF-8 output on Windows console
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

ZENODO_RECORD_ID = "3685316"
ZENODO_API_URL = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
DEFAULT_RAW_DIR = Path("data/raw/rt_bene")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DriveGuard AI -- RT-BENE Dataset Official Zenodo Acquisition & Verification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dest",
        type=str,
        default=str(DEFAULT_RAW_DIR),
        help="Target directory for downloaded archives and extracted data.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        default=True,
        help="Extract .tar archives after checksum verification.",
    )
    parser.add_argument(
        "--no-extract",
        dest="extract",
        action="store_false",
        help="Skip extraction of .tar archives (download and verify only).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify checksums of existing local files without downloading.",
    )
    parser.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="Optional subset of subjects to download (e.g. s000 s001). Default: all 17 subjects.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Socket timeout in seconds for HTTP requests.",
    )
    return parser.parse_args()


def fetch_zenodo_metadata(timeout: int = 30) -> Dict[str, Any]:
    """Fetches official record metadata and file listings directly from Zenodo API."""
    req = urllib.request.Request(
        ZENODO_API_URL,
        headers={"User-Agent": "DriveGuard-AI-Downloader/1.0 (Academic Research; Win64)"},
    )
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def compute_md5(file_path: Path, block_size: int = 1024 * 1024) -> str:
    """Computes MD5 hash of a local file."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(block_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file_resumable(
    url: str,
    target_path: Path,
    expected_md5: str,
    expected_size: int,
    timeout: int = 30,
    max_retries: int = 15,
) -> bool:
    """Downloads a file using HTTP Range headers for resumability, verifying MD5 upon completion."""
    ctx = ssl.create_default_context()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # If file exists and size matches, check MD5 immediately
    if target_path.exists() and target_path.stat().st_size == expected_size:
        print(f"  [CHECK] Verifying existing {target_path.name} ({expected_size / 1024 / 1024:.2f} MB)...", end="")
        current_md5 = compute_md5(target_path)
        if current_md5.lower() == expected_md5.lower():
            print(" MATCHED (Skipping download)")
            return True
        else:
            print(f" MISMATCH ({current_md5} != {expected_md5}). Re-downloading.")
            target_path.unlink(missing_ok=True)

    for attempt in range(1, max_retries + 1):
        existing_size = target_path.stat().st_size if target_path.exists() else 0
        headers = {"User-Agent": "DriveGuard-AI-Downloader/1.0"}

        if existing_size > 0 and existing_size < expected_size:
            headers["Range"] = f"bytes={existing_size}-"
            print(f"  [RESUME] Attempt {attempt}: Resuming from byte {existing_size} ({existing_size / 1024 / 1024:.2f} MB)...")
        elif existing_size >= expected_size:
            existing_size = 0
            headers = {"User-Agent": "DriveGuard-AI-Downloader/1.0"}

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                mode = "ab" if (existing_size > 0 and resp.status == 206) else "wb"
                if mode == "wb":
                    existing_size = 0

                downloaded = existing_size
                block_size = 512 * 1024  # 512 KB chunks

                with open(target_path, mode) as f:
                    while True:
                        chunk = resp.read(block_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if expected_size > 0:
                            pct = (downloaded / expected_size) * 100
                            print(
                                f"\r    Downloading {target_path.name}: {downloaded / 1024 / 1024:.1f}/{expected_size / 1024 / 1024:.1f} MB ({pct:5.1f}%)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(
                                f"\r    Downloading {target_path.name}: {downloaded / 1024 / 1024:.1f} MB",
                                end="",
                                flush=True,
                            )
                print()

                # If connection closed prematurely before full file was received
                if expected_size > 0 and downloaded < expected_size:
                    raise ConnectionResetError(f"Incomplete download: received {downloaded}/{expected_size} bytes")

            # Check MD5 only when all bytes were received
            current_md5 = compute_md5(target_path)
            if current_md5.lower() == expected_md5.lower():
                print(f"  [OK] MD5 verified: {target_path.name} ({current_md5})")
                return True
            else:
                print(f"  [WARNING] MD5 mismatch on attempt {attempt}: got {current_md5}, expected {expected_md5}")
                target_path.unlink(missing_ok=True)
                time.sleep(1)

        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ConnectionResetError) as exc:
            print(f"\n  [ERROR] Network drop on attempt {attempt}: {exc}. Retrying in 2s...")
            time.sleep(2)
        except Exception as exc:
            print(f"\n  [ERROR] Unexpected error on attempt {attempt}: {exc}")
            time.sleep(2)

    return False


def extract_tar_archive(tar_path: Path, extract_dir: Path) -> int:
    """Extracts a tar archive safely into the destination directory."""
    print(f"  [EXTRACT] Extracting {tar_path.name} to {extract_dir}...")
    extracted_count = 0
    try:
        with tarfile.open(tar_path, "r") as tf:
            # Check for unsafe paths
            for member in tf.getmembers():
                if member.name.startswith("/") or ".." in member.name:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
            tf.extractall(extract_dir)
            extracted_count = len([m for m in tf.getmembers() if not m.isdir()])
        print(f"  [OK] Successfully extracted {extracted_count} files from {tar_path.name}")
        return extracted_count
    except Exception as exc:
        print(f"  [FAIL] Error extracting {tar_path.name}: {exc}", file=sys.stderr)
        return 0


def main() -> None:
    args = parse_args()
    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("  DriveGuard AI -- RT-BENE Dataset Official Zenodo Acquisition & Verification")
    print("=" * 76)
    print(f"  Zenodo Record:  https://zenodo.org/records/{ZENODO_RECORD_ID}")
    print(f"  Destination:    {dest_dir.resolve()}")
    print("-" * 76)

    # 1. Fetch metadata from official Zenodo API
    print("Fetching official Zenodo record metadata...")
    try:
        meta = fetch_zenodo_metadata(timeout=args.timeout)
    except Exception as exc:
        print(f"[FATAL] Failed to contact Zenodo API: {exc}", file=sys.stderr)
        sys.exit(1)

    record_meta = meta.get("metadata", {})
    files = meta.get("files", [])
    print(f"  Title:        {record_meta.get('title')}")
    print(f"  License:      {record_meta.get('license', {}).get('id', 'CC-BY-NC-SA-4.0')}")
    print(f"  Total Files:  {len(files)}")
    total_bytes = sum(f.get("size", 0) for f in files)
    print(f"  Total Size:   {total_bytes / 1024 / 1024:.2f} MB ({total_bytes / 1024 / 1024 / 1024:.3f} GB)")
    print("-" * 76)

    # 2. Filter files if --subjects specified
    allowed_subs = set(args.subjects) if args.subjects else None
    targets: List[Dict[str, Any]] = []

    for f in files:
        fname = f.get("key") or f.get("filename")
        if not fname:
            continue
        # Always include subjects metadata CSV
        if fname == "rt_bene_subjects.csv":
            targets.append(f)
            continue
        # Subject filter check
        if allowed_subs:
            sub_id = fname.split("_")[0]
            if sub_id not in allowed_subs:
                continue
        targets.append(f)

    print(f"Target files to verify/download: {len(targets)}")

    # 3. Verification or Download
    success_count = 0
    fail_count = 0

    for idx, f in enumerate(targets, 1):
        fname = f.get("key") or f.get("filename")
        size = f.get("size", 0)
        expected_md5 = f.get("checksum", "")
        if expected_md5.startswith("md5:"):
            expected_md5 = expected_md5[4:]

        download_url = f.get("links", {}).get("self") or f.get("links", {}).get("download")
        if not download_url:
            download_url = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/{fname}/content"

        target_file = dest_dir / fname
        print(f"\n[{idx}/{len(targets)}] {fname} ({size / 1024 / 1024:.2f} MB)")

        if args.verify_only:
            if not target_file.exists():
                print(f"  [MISSING] File not found: {target_file}")
                fail_count += 1
            else:
                curr_md5 = compute_md5(target_file)
                if curr_md5.lower() == expected_md5.lower():
                    print(f"  [OK] Verified MD5: {curr_md5}")
                    success_count += 1
                else:
                    print(f"  [FAIL] MD5 mismatch: {curr_md5} != {expected_md5}")
                    fail_count += 1
        else:
            ok = download_file_resumable(
                url=download_url,
                target_path=target_file,
                expected_md5=expected_md5,
                expected_size=size,
                timeout=args.timeout,
            )
            if ok:
                success_count += 1
            else:
                fail_count += 1

    print("\n" + "=" * 76)
    print(f"Download/Verification complete: {success_count} succeeded, {fail_count} failed.")
    print("=" * 76)

    if fail_count > 0:
        print(f"[FATAL] {fail_count} files failed download or checksum verification.", file=sys.stderr)
        sys.exit(1)

    # 4. Extract archives if requested
    if args.extract and not args.verify_only:
        print("\nExtracting all verified .tar archives...")
        total_extracted = 0
        tar_files = sorted(list(dest_dir.glob("*.tar")))
        for tar_f in tar_files:
            total_extracted += extract_tar_archive(tar_f, dest_dir)
        print(f"\n[DONE] Extraction complete: {total_extracted} total eye images extracted.")
        print("Original .tar archives and .csv label files preserved under:", dest_dir)


if __name__ == "__main__":
    main()
