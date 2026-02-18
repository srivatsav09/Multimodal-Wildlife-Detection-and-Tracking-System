# Wildlife Detection & Real-Time Alert System

> A real-time AI-powered system to detect and track wildlife intrusions, reducing human–wildlife conflict through multimodal sensor fusion and IoT-based alerting.

---

## Table of Contents
- [Overview](#overview)
- [Key Results](#key-results)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model & Training](#model--training)
- [Multi-Object Tracking](#multi-object-tracking)
- [Sensor Fusion](#sensor-fusion)
- [IoT Alert System](#iot-alert-system)
- [Benchmarking](#benchmarking)
- [Setup & Usage](#setup--usage)
- [Tech Stack](#tech-stack)

---

## Overview

This system addresses human–wildlife conflict by deploying a computer vision pipeline at the edge. It detects wildlife (elephants, wild boars, deer, leopards) from live video feeds, tracks individual animals across frames, validates detections with hardware sensors to suppress false positives, and triggers multi-channel alerts to rangers in real time.

**Core pipeline:**
```
Raw Video Feed → YOLOv8 Detection → DeepSORT Tracking → PIR/Ultrasonic Validation → IoT Alert
```

---

## Key Results

| Metric | Value |
|---|---|
| mAP@0.5 | **0.784** |
| Precision | 91.5% |
| Recall | 89.7% |
| F1-Score | 90.6% |
| Inference Speed | **15.4 ms/frame** |
| False Positive Reduction | **64.4%** (14.6% → 5.2%) |
| Tracking MOTA | 87.4% |
| Tracking MOTP | 85.9% |
| Re-ID after Occlusion | ~89% |
| Alert Delivery Success | 97.3% |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        INPUT LAYER                          │
│           Camera Feed (Video / Frames / Webcam)             │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│                   DETECTION LAYER                           │
│     YOLOv8 (Anchor-free, FPN, NMS, Transfer Learning)      │
│     Output: Bounding boxes + Class labels + Confidence      │
└─────────────────────┬───────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────┐
│                   TRACKING LAYER                            │
│   DeepSORT: Kalman Filter + Hungarian Algorithm + ReID      │
│   Output: Persistent unique IDs across frames               │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│               SENSOR FUSION LAYER                           │
│   PIR Sensor (infrared motion) + Ultrasonic (distance)      │
│   Two-step confirmation before alert trigger                │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│                  IoT ALERT LAYER                            │
│        GSM (SMS) / Wi-Fi MQTT / LoRa (remote areas)        │
│        Buzzer + LED + Siren deterrents                      │
└──────────────┬──────────────────────────────────────────────┘
               │
┌──────────────▼──────────────────────────────────────────────┐
│               LOGGING & DASHBOARD                           │
│   PostgreSQL + Flask/Firebase + detections.csv              │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
wildlife-detection-alert-system/
│
├── README.md                         # Project overview and documentation
├── requirements.txt                  # Python dependencies
├── .gitignore
│
├── src/                              # All source code
│   ├── train.py                      # YOLOv8 training script (DetectionTrainer + custom Loss)
│   ├── detect.py                     # Inference + DeepSORT tracking pipeline
│   │
│   └── tracker/                      # DeepSORT multi-object tracking module
│       ├── configs/
│       │   └── deep_sort.yaml        # Tracker hyperparameters (max_age, nn_budget, etc.)
│       ├── deep_sort/
│       │   ├── deep_sort.py          # Main DeepSORT orchestration class
│       │   ├── deep/
│       │   │   ├── model.py              # ReID CNN appearance embedding network
│       │   │   ├── feature_extractor.py  # Embedding extraction for re-identification
│       │   │   ├── evaluate.py           # ReID model evaluation
│       │   │   └── checkpoint/
│       │   │       └── ckpt.t7           # Pre-trained ReID weights
│       │   └── sort/
│       │       ├── tracker.py            # Track lifecycle (tentative → confirmed → deleted)
│       │       ├── track.py              # Track state machine
│       │       ├── kalman_filter.py      # Motion prediction via Kalman filter
│       │       ├── linear_assignment.py  # Hungarian algorithm for detection–track assignment
│       │       ├── nn_matching.py        # Nearest-neighbor distance metric for ReID
│       │       ├── detection.py          # Detection data container
│       │       ├── iou_matching.py       # IoU-based distance for association
│       │       └── preprocessing.py      # NMS and bbox preprocessing
│       └── utils/
│           ├── parser.py             # YAML config parser
│           ├── draw.py               # Bounding box and trail visualization
│           ├── tools.py              # Utility functions
│           ├── evaluation.py         # MOT metrics (MOTA, MOTP)
│           └── log.py                # Logging helpers
│
├── configs/
│   └── dataset.yaml                  # Dataset config: class names, paths, splits
│
├── weights/
│   └── yolov8l.pt                    # Fine-tuned YOLOv8-Large weights (custom wildlife dataset)
│
├── outputs/
│   └── detections.csv                # Per-frame log: class, confidence, bbox, track_id
│
└── docs/
    └── capstone.docx                 # Full project report
```

---

## Dataset

| Property | Detail |
|---|---|
| Total Images | ~13,879 annotated frames |
| Species | Elephants, Wild Boars, Deer, Leopards |
| Source | COCO + Open Images + custom wildlife footage |
| Image Size | 640 × 640 |
| Split | 80% train / 10% val / 10% test (time-aware for video) |

**Video frame counts per class:**

| Species | Frames |
|---|---|
| Wild Boar | ~18,500 |
| Deer | ~17,200 |
| Elephant | ~15,000 |
| Leopard | ~12,800 |

**Augmentation pipeline:**
- Random horizontal flip & rotation
- Brightness/contrast jitter
- Gaussian noise injection
- Motion blur simulation
- Synthetic occlusion
- Histogram equalization (low-light)
- Duplicate frame removal (prevents overfitting)

---

## Model & Training

### Object Detection — YOLOv8

- **Architecture:** Anchor-free detection head with Feature Pyramid Network (FPN)
- **Training strategy:** Transfer learning from COCO pretrained weights
- **Loss:** Box regression loss (IoU-based) + BCE classification loss + DFL loss
- **Input:** 640×640 RGB
- **Confidence threshold:** ~0.35–0.40 (optimized via PR-curve analysis)
- **NMS:** Applied post-detection to suppress overlapping boxes

### Per-class Detection Performance

| Species | Precision | Avg IoU |
|---|---|---|
| Elephant | 94.2% | 89.5% |
| Wild Boar | 92.5% | 87.8% |
| Deer | 90.3% | 85.3% |
| Leopard | 88.9% | 83.6% |

---

## Multi-Object Tracking

**Algorithm:** DeepSORT (Deep Simple Online and Realtime Tracking)

| Component | Role |
|---|---|
| Kalman Filter | Predicts next bounding box position using motion dynamics |
| Hungarian Algorithm | Solves the assignment problem between detections and existing tracks |
| Appearance Embedding (ReID) | CNN-based feature extractor for identity-consistent tracking across frames |

**Tracking metrics:**

| Metric | Value |
|---|---|
| MOTA (Multi-Object Tracking Accuracy) | 87.4% |
| MOTP (Multi-Object Tracking Precision) | 85.9% |
| ID Switches | ~1.4 / min |
| ID Consistency | 92% |
| Re-ID success after occlusion | ~89% |

---

## Sensor Fusion

Hardware sensors validate vision detections before triggering alerts — significantly reducing false positives.

### Two-step Validation Logic
```
1. YOLO detection confidence ≥ threshold
2. PIR sensor confirms motion AND Ultrasonic sensor confirms object in range
→ Only then: alert is triggered
```

### Sensor Performance

| Sensor | Accuracy | Error Condition |
|---|---|---|
| PIR (Passive Infrared) | 93.2% | FP rate: 5.8% in high-heat environments |
| Ultrasonic | 95.1% | Max deviation ±0.3m; 6.8% error in rain/fog |

### Impact of Sensor Fusion

| Metric | Before Fusion | After Fusion | Improvement |
|---|---|---|---|
| False Positive Rate | 14.6% | 5.2% | **↓ 64.4%** |
| False Negative Rate | 8.9% | 3.7% | ↓ 58.4% |

---

## IoT Alert System

| Channel | Latency | Use Case |
|---|---|---|
| Wi-Fi (MQTT) | ~1.7s | Connected areas / ranger stations |
| GSM (SMS) | ~3.2s | Mobile ranger alerts |
| LoRa | ~4.5s | Remote / off-grid locations |

**Alert delivery success rate: 97.3%**

Physical deterrents triggered on detection:
- Buzzer (0.8s trigger time)
- LED flashing lights
- Local siren activation
- Offline store-and-forward for connectivity gaps

---

## Benchmarking

Comparison of detection models on the same wildlife dataset:

| Model | Precision | Recall | F1 | Inference Time |
|---|---|---|---|---|
| **YOLOv8 (ours)** | **91.5%** | **89.7%** | **90.6%** | **15.4 ms/frame** |
| YOLOv5 | 88.3% | 87.2% | 87.7% | 18.3 ms/frame |
| Faster R-CNN | 89.2% | 88.9% | 89.0% | 47.6 ms/frame |
| SSD | 85.1% | 83.9% | 84.5% | 12.1 ms/frame |

**Conclusion:** YOLOv8 achieves the best accuracy–latency tradeoff, making it suitable for real-time edge deployment.

---

## Setup & Usage

### Prerequisites

```bash
pip install -r requirements.txt
```

### Training

```bash
python src/train.py model=weights/yolov8l.pt data=configs/dataset.yaml epochs=100 imgsz=640
```

### Inference + Tracking

```bash
python src/detect.py model=weights/yolov8l.pt source=<path_to_video_or_image> conf=0.4
```

Output: Annotated video with bounding boxes, unique track IDs, and motion trails. Detection logs saved to `outputs/detections.csv`.

### detections.csv Format

```
frame, class_name, confidence, x1, y1, x2, y2, track_id
1,     buffalo,    0.895,      223, 48, 640, 322, 1
```

---

## Tech Stack

| Category | Tools |
|---|---|
| Detection | YOLOv8 (Ultralytics), PyTorch |
| Tracking | DeepSORT, Kalman Filter, Hungarian Algorithm |
| Computer Vision | OpenCV, NumPy |
| Hardware | Jetson Nano / Raspberry Pi, PIR sensor, Ultrasonic sensor |
| IoT & Comms | MQTT, GSM, LoRa |
| Backend | Flask / Firebase, PostgreSQL |
| Config Management | Hydra, YAML |
| Deployment | Docker, Edge (Jetson Nano) |
