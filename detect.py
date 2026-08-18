"""
Runs YOLOv8 object detection on an image, folder of images, or video stream,
and saves annotated output.

The Roboflow API key (used only when re-downloading/refreshing the training
dataset) is read from the ROBOFLOW_API_KEY environment variable.

Usage:
    python detect.py --weights yolov8n.pt --source path/to/image.jpg --conf 0.3
"""

import argparse

from ultralytics import YOLO


def detect(weights: str, source: str, conf: float):
    model = YOLO(weights)
    results = model.predict(source=source, conf=conf, save=True)
    print(f"Predictions saved to: {results[0].save_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="yolov8n.pt", help="Path to model weights")
    parser.add_argument("--source", required=True, help="Image, folder, or video path")
    parser.add_argument("--conf", type=float, default=0.3, help="Confidence threshold")
    args = parser.parse_args()

    detect(args.weights, args.source, args.conf)
