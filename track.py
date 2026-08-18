"""
Real-time object detection + multi-object tracking on a video source
(webcam or video file), using YOLOv8's built-in tracker (ByteTrack) to
assign persistent IDs to objects across frames.

Usage:
    python track.py --weights yolov8n.pt --source video.mp4 --output tracked.mp4
    python track.py --weights yolov8n.pt --source 0   # webcam
"""

import argparse

from ultralytics import YOLO


def track(weights: str, source: str, conf: float, tracker: str):
    model = YOLO(weights)
    results = model.track(
        source=source,
        conf=conf,
        tracker=tracker,
        save=True,
        persist=True,
    )
    print(f"Tracked output saved to: {results[0].save_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--source", required=True, help="Video path, or '0' for webcam")
    parser.add_argument("--conf", type=float, default=0.3)
    parser.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    args = parser.parse_args()

    track(args.weights, args.source, args.conf, args.tracker)
