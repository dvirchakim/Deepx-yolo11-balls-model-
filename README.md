# DEEPX YOLO11 Ball Detection Model

A YOLOv11m model compiled for DEEPX M1 NPU for real-time ball detection in billiards/pool applications.

![Detection Result](images/result_v2_rgb.jpg)
![WhatsApp Image 2026-01-01 at 16 57 49](https://github.com/user-attachments/assets/0fa14209-ef77-4727-a5ca-030cc640ea56)

## Overview

This repository contains everything needed to compile, deploy, and run a YOLO11 ball detection model on DEEPX NPU hardware. The model detects 6 types of colored balls with high accuracy (0.80-0.93 confidence).

### Detected Classes
| Class ID | Ball Type |
|----------|-----------|
| 0 | Black Ball |
| 1 | Blue Ball |
| 2 | Green Ball |
| 3 | Pink Ball |
| 4 | Red Ball |
| 5 | Yellow Ball |

## Model Specifications

| Property | Value |
|----------|-------|
| Base Model | YOLOv11m |
| Input Shape | [1, 3, 640, 640] (NCHW) / [1, 640, 640, 3] (NHWC for DXNN) |
| Output Shape | [1, 10, 8400] |
| Output Format | xywh (center) + 6 class scores |
| ONNX Opset | 21 |
| DXNN Size | ~42 MB |

## Repository Structure

```
├── configs/
│   └── kbest_opset21.json      # Compilation configuration
├── scripts/
│   ├── ball_detector.py        # Main inference script with camera support
│   ├── test_inference.py       # Single image test script
│   └── compare_onnx_dxnn.py    # ONNX vs DXNN comparison tool
├── images/
│   ├── frame_000185.jpg        # Sample test image
│   └── result_v2_rgb.jpg       # Detection result
├── models/
│   ├── kbest.pt
│   ├── kbest_opset21.onnx
│   └── kbest_opset21_v2.dxnn
└── docs/
    ├── COMPILATION.md          # Compilation guide
    └── DEPLOYMENT.md           # Deployment guide
```

## Quick Start

### Prerequisites

- DEEPX M1 NPU device with firmware v2.4.0+
- dx-runtime installed with Python virtual environment
- OpenCV Python

### Running Inference

```bash
# Activate the dx-runtime virtual environment
source /path/to/dx-runtime/venv-dx-runtime/bin/activate

# Run on a single image
python scripts/test_inference.py

# Run with camera stream
python scripts/ball_detector.py --model /path/to/kbest_opset21_v2.dxnn --camera 0 --conf 0.5
```

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `/tmp/kbest_opset21_v2.dxnn` | Path to DXNN model file |
| `--camera` | `0` | Camera index |
| `--conf` | `0.25` | Confidence threshold |
| `--iou` | `0.45` | IOU threshold for NMS |
| `--show` | `False` | Show video window |
| `--save` | `None` | Save output video to file |

## Compilation Guide

See [docs/COMPILATION.md](docs/COMPILATION.md) for detailed compilation instructions.

### Quick Compilation Steps

1. **Prepare the ONNX model** with opset 21
2. **Create configuration JSON** with preprocessing options
3. **Run the DEEPX compiler** in Docker:

```bash
docker exec deepx-compiler /build/dx_com_M1_v2.1.0-rc.4/dx_com/dx_com \
    -m /models/kbest_opset21.onnx \
    -c /models/kbest_opset21.json \
    -o /models/output \
    --opt_level 1
```

### Configuration File

The compilation config (`configs/kbest_opset21.json`) includes preprocessing that embeds normalization into the NPU graph:

```json
{
  "inputs": {
    "images": [1, 3, 640, 640]
  },
  "calibration_num": 1,
  "calibration_method": "ema",
  "default_loader": {
    "dataset_path": "/models/calibration_dataset",
    "file_extensions": ["jpeg", "jpg", "png"],
    "preprocessings": [
      {"resize": {"width": 640, "height": 640}},
      {"convertColor": {"form": "BGR2RGB"}},
      {"div": {"x": 255.0}},
      {"transpose": {"axis": [2, 0, 1]}},
      {"expandDim": {"axis": 0}}
    ]
  }
}
```

**Important**: The `div: 255.0` preprocessing is embedded into the NPU graph, so input should be **uint8 [0-255]** not normalized float32.

## Deployment Guide

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for detailed deployment instructions.

### NPU Firmware Update

The model requires NPU firmware v2.4.0 or higher. To update:

```bash
# Clone firmware repository
git clone https://github.com/DEEPX-AI/dx_fw.git
cd dx_fw
git checkout d3e0004a70d7e6dd71b33e6fce8a849c9ef3369f

# Stop service, update firmware, restart
sudo systemctl stop dxrt.service
sudo dxrt-cli -u ./m1/latest/mdot2/fw.bin
sudo systemctl start dxrt.service
```

### Transfer Model to Device

```bash
scp kbest_opset21_v2.dxnn user@device:/tmp/
scp scripts/ball_detector.py user@device:/home/user/
```

## Preprocessing Pipeline

The inference pipeline uses letterbox preprocessing to maintain aspect ratio:

1. **Letterbox Resize**: Scale image to fit 640x640 while maintaining aspect ratio
2. **Padding**: Add gray (114, 114, 114) padding to reach 640x640
3. **Color Conversion**: BGR → RGB
4. **Format**: uint8 NHWC [1, 640, 640, 3]

## Postprocessing Pipeline

1. **Parse Output**: [1, 10, 8400] → transpose to [8400, 10]
2. **Extract Boxes**: First 4 values are xywh (center format)
3. **Extract Scores**: Last 6 values are class scores
4. **Filter by Confidence**: Keep detections above threshold
5. **Convert Coordinates**: xywh (center) → xyxy (corner)
6. **Scale to Original**: Remove padding offset and scale
7. **Apply NMS**: Non-Maximum Suppression to remove duplicates

## Performance

### Detection Accuracy
| Metric | Value |
|--------|-------|
| Detection Confidence | 0.80 - 0.93 |
| Classes Detected | 6/6 |
| Input Resolution | 640x640 |

### FPS Benchmark (DEEPX M1 NPU)

Tested on 69 images × 3 iterations = 207 total inferences:

| Metric | Value |
|--------|-------|
| **End-to-end FPS** | **18.4 FPS** |
| **Inference-only FPS** | **19.6 FPS** |

#### Timing Breakdown (Average)
| Stage | Time |
|-------|------|
| Preprocess (letterbox + BGR→RGB) | 3.32 ms |
| **NPU Inference** | **50.92 ms** |
| Postprocess | 0.15 ms |
| **Total** | **54.39 ms** |

Run the benchmark yourself:
```bash
python scripts/benchmark_fps.py
```

## References

- [DEEPX AI GitHub](https://github.com/DEEPX-AI)
- [dx-all-suite](https://github.com/DEEPX-AI/dx-all-suite)
- [dx_fw (Firmware)](https://github.com/DEEPX-AI/dx_fw)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

- DEEPX AI for the NPU hardware and SDK
- Ultralytics for the YOLO architecture
