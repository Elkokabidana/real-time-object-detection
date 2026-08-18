# Real-Time Object Detection & Tracking

A YOLOv8-based pipeline for training a custom object detector and running
real-time detection with persistent multi-object tracking (via ByteTrack)
on video streams.

## What it does
- Downloads a custom-labeled dataset from Roboflow and fine-tunes YOLOv8.
- Runs detection on images/folders/video.
- Runs real-time tracking on video or webcam input, assigning a
  persistent ID to each object across frames — the basis for target-lock
  style functionality (following a specific object as it moves).

## Tech stack
Python, Ultralytics YOLOv8, ByteTrack, Roboflow

## Project structure
```
real-time-object-detection/
├── train.py     # download dataset + fine-tune YOLOv8
├── detect.py     # run detection on images/video
├── track.py       # real-time multi-object tracking with persistent IDs
└── requirements.txt
```

## Usage
```bash
pip install -r requirements.txt
export ROBOFLOW_API_KEY="your-key-here"

# Train
python train.py --workspace <workspace> --project <project> --version 2 --epochs 30

# Detect on an image/folder
python detect.py --weights runs/detect/train/weights/best.pt --source path/to/images

# Track objects in a video with persistent IDs
python track.py --weights runs/detect/train/weights/best.pt --source video.mp4
```
