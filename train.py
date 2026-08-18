"""
Downloads a custom Roboflow dataset and fine-tunes a YOLOv8 detector on it.

The Roboflow API key is read from the ROBOFLOW_API_KEY environment
variable -- never hardcode credentials in source code.

Usage:
    export ROBOFLOW_API_KEY="your-key-here"
    python train.py --workspace elham-kokabidana --project objects-xajs4 \
                     --version 2 --epochs 30
"""

import argparse
import os

from roboflow import Roboflow
from ultralytics import YOLO


def download_dataset(workspace: str, project_name: str, version: int, api_key: str):
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    return project.version(version).download("yolov8")


def train(dataset_location: str, epochs: int, base_model: str = "yolov8n.pt"):
    model = YOLO(base_model)
    return model.train(data=f"{dataset_location}/data.yaml", epochs=epochs, plots=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--base-model", default="yolov8n.pt")
    args = parser.parse_args()

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise EnvironmentError("Set the ROBOFLOW_API_KEY environment variable first.")

    dataset = download_dataset(args.workspace, args.project, args.version, api_key)
    train(dataset.location, args.epochs, args.base_model)


if __name__ == "__main__":
    main()
