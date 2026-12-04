"""Sequential video processing script with facial landmark extraction and ground truth alignment.

Streams video frames sequentially without accumulating frames in memory, preserves
native video frame timing, and outputs synchronized EAR/MAR/HeadPose measurements.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import GenericVideoDataset, YawDDAnnotationParser
from src.detection.face_mesh import FaceMeshDetector


def process_single_video(
    video_path: Path,
    annotation_path: Optional[Path],
    detector: FaceMeshDetector,
    csv_writer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Streams frames from a video, extracts facial landmarks and records measurements.

    Args:
        video_path: Path to input video file.
        annotation_path: Path to matching annotation file (optional).
        detector: Initialized FaceMeshDetector instance.
        csv_writer: Optional csv.writer to stream frame measurements directly to disk.

    Returns:
        Dict[str, Any]: Summary metrics for the processed video.
    """
    # 1. Parse annotations if available
    annotations: Dict[int, Dict[str, Any]] = {}
    if annotation_path and annotation_path.is_file():
        if annotation_path.suffix.lower() == ".txt":
            annotations = YawDDAnnotationParser.parse(annotation_path)

    # 2. Open streaming dataset loader (zero RAM accumulation)
    dataset = GenericVideoDataset(
        video_path=video_path,
        annotations=annotations,
        convert_to_rgb=False,  # Detector handles conversion
    )

    total_frames = len(dataset)
    detected_faces = 0
    start_time = time.perf_counter()

    ears: List[float] = []
    mars: List[float] = []

    for sample in dataset.stream_frames():
        f_start = time.perf_counter()
        res = detector.process_frame(sample.frame, is_rgb=False)
        f_latency_ms = (time.perf_counter() - f_start) * 1000.0

        if res.face_detected:
            detected_faces += 1
            if res.ear_mean is not None:
                ears.append(res.ear_mean)
            if res.mar is not None:
                mars.append(res.mar)

        # Ground truth
        gt_label = sample.ground_truth.get("raw_label") if sample.ground_truth else "N/A"
        is_yawn = sample.ground_truth.get("is_yawning") if sample.ground_truth else False

        hp = res.head_pose
        pitch = hp.pitch if (hp and hp.success) else None
        yaw = hp.yaw if (hp and hp.success) else None
        roll = hp.roll if (hp and hp.success) else None

        if csv_writer is not None:
            csv_writer.writerow(
                [
                    video_path.name,
                    sample.frame_idx,
                    f"{sample.timestamp:.4f}",
                    int(res.face_detected),
                    f"{res.ear_left:.4f}" if res.ear_left is not None else "",
                    f"{res.ear_right:.4f}" if res.ear_right is not None else "",
                    f"{res.ear_mean:.4f}" if res.ear_mean is not None else "",
                    f"{res.mar:.4f}" if res.mar is not None else "",
                    f"{res.mar_outer:.4f}" if res.mar_outer is not None else "",
                    f"{pitch:.2f}" if pitch is not None else "",
                    f"{yaw:.2f}" if yaw is not None else "",
                    f"{roll:.2f}" if roll is not None else "",
                    gt_label,
                    int(is_yawn),
                    f"{f_latency_ms:.2f}",
                ]
            )

    elapsed_time = time.perf_counter() - start_time
    proc_fps = (total_frames / elapsed_time) if elapsed_time > 0 else 0.0
    detection_rate = (detected_faces / total_frames * 100.0) if total_frames > 0 else 0.0

    return {
        "video": video_path.name,
        "total_frames": total_frames,
        "detected_faces": detected_faces,
        "detection_rate_pct": round(detection_rate, 2),
        "mean_ear": round(sum(ears) / len(ears), 4) if ears else None,
        "mean_mar": round(sum(mars) / len(mars), 4) if mars else None,
        "elapsed_seconds": round(elapsed_time, 2),
        "processing_fps": round(proc_fps, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Process video clips through MediaPipe landmark pipeline.")
    parser.add_argument(
        "--video-dir",
        type=str,
        default="data/raw/yawdd",
        help="Directory containing video clips and optional matching annotations.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default="data/processed/yawdd_landmark_measurements.csv",
        help="Path to output CSV file for frame measurements.",
    )
    parser.add_argument(
        "--output-summary",
        type=str,
        default="reports/landmark_pipeline_summary.json",
        help="Path to output JSON summary file.",
    )
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    if not video_dir.is_dir():
        print(f"Error: Video directory not found: {video_dir}")
        sys.exit(1)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    summary_path = Path(args.output_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    video_files = sorted(list(video_dir.glob("*.avi")) + list(video_dir.glob("*.mp4")))
    if not video_files:
        print(f"No video files found in {video_dir}")
        sys.exit(0)

    print(f"Found {len(video_files)} video clips in {video_dir}. Initializing FaceMeshDetector...")

    csv_headers = [
        "video_name",
        "frame_idx",
        "timestamp_sec",
        "face_detected",
        "ear_left",
        "ear_right",
        "ear_mean",
        "mar_inner",
        "mar_outer",
        "pitch_deg",
        "yaw_deg",
        "roll_deg",
        "ground_truth_label",
        "is_yawning",
        "latency_ms",
    ]

    summaries = []
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_headers)

        with FaceMeshDetector(static_image_mode=False, refine_landmarks=True) as detector:
            for v_idx, v_path in enumerate(video_files, 1):
                annot_path = v_path.with_suffix(".txt")
                if not annot_path.exists():
                    annot_path = None

                print(f"[{v_idx}/{len(video_files)}] Processing {v_path.name} (annotation: {annot_path.name if annot_path else 'None'})...")
                res = process_single_video(v_path, annot_path, detector, csv_writer=writer)
                summaries.append(res)
                print(
                    f"   Finished {res['total_frames']} frames in {res['elapsed_seconds']}s "
                    f"({res['processing_fps']} FPS) | Face Detection: {res['detection_rate_pct']}% | "
                    f"Mean EAR: {res['mean_ear']} | Mean MAR: {res['mean_mar']}"
                )

    summary_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_videos_processed": len(video_files),
        "measurements_file": str(output_csv),
        "video_summaries": summaries,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    print(f"\nMeasurements written to: {output_csv}")
    print(f"Pipeline summary written to: {summary_path}")


if __name__ == "__main__":
    main()
