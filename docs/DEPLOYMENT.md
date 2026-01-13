# DXNN Model Deployment Guide

This guide explains how to deploy and run a compiled DXNN model on DEEPX M1 NPU hardware.

## Prerequisites

- DEEPX M1 NPU device (e.g., Raspberry Pi with M.2 NPU module)
- dx-runtime installed
- Python 3.8+
- OpenCV Python
- Compiled `.dxnn` model file

## Step 1: Check NPU Firmware Version

The model requires NPU firmware v2.4.0 or higher:

```bash
# Check current firmware version
dxrt-cli -g /path/to/fw.bin

# Or check via dx_engine
python3 -c "from dx_engine import InferenceEngine; e = InferenceEngine('/tmp/model.dxnn')"
```

If you see an error like:
```
RuntimeError: The current firmware version is 2.1.4. Please update your firmware to version 2.4.0 or higher.
```

You need to update the firmware.

## Step 2: Update NPU Firmware (if needed)

```bash
# Clone firmware repository
cd /tmp
git clone https://github.com/DEEPX-AI/dx_fw.git
cd dx_fw
git checkout d3e0004a70d7e6dd71b33e6fce8a849c9ef3369f

# Check available modules
ls m1/latest/
# mdot2/  h1/

# Stop the dxrt service
sudo systemctl stop dxrt.service

# Update firmware (use mdot2 for M.2 module, h1 for H1 board)
sudo dxrt-cli -u ./m1/latest/mdot2/fw.bin

# Restart service
sudo systemctl start dxrt.service

# Verify service is running
systemctl status dxrt.service
```

## Step 3: Set Up Python Environment

```bash
# Activate dx-runtime virtual environment
source /path/to/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate

# Verify dx_engine is available
python3 -c "from dx_engine import InferenceEngine; print('OK')"

# Install additional dependencies if needed
pip install opencv-python numpy
```

## Step 4: Transfer Files to Device

```bash
# From your development machine
scp kbest_opset21_v2.dxnn user@device:/tmp/
scp ball_detector.py user@device:/home/user/
scp test_inference.py user@device:/tmp/

# Or use pscp on Windows
pscp -pw password model.dxnn user@device:/tmp/
```

## Step 5: Test Model Loading

```bash
# On the device
source /path/to/venv-dx-runtime/bin/activate

python3 -c "
from dx_engine import InferenceEngine
e = InferenceEngine('/tmp/kbest_opset21_v2.dxnn')
print('Input:', e.get_input_tensors_info())
print('Output:', e.get_output_tensors_info())
"
```

Expected output:
```
Input: [{'name': 'images', 'shape': [1, 640, 640, 3], 'dtype': <class 'numpy.uint8'>, 'elem_size': 1}]
Output: [{'name': 'output0', 'shape': [1, 10, 8400], 'dtype': <class 'numpy.float32'>, 'elem_size': 4}]
```

## Step 6: Run Inference

### Single Image Test

```bash
python3 /tmp/test_inference.py
```

### Camera Stream

```bash
# Find available cameras
ls /dev/video*
v4l2-ctl --list-devices

# Run with camera
python3 ball_detector.py --model /tmp/kbest_opset21_v2.dxnn --camera 0 --conf 0.5 --show
```

## Input/Output Specifications

### Input Format

| Property | Value |
|----------|-------|
| Shape | [1, 640, 640, 3] |
| Format | NHWC (batch, height, width, channels) |
| Data Type | uint8 |
| Color Space | RGB |
| Value Range | 0-255 |

### Output Format

| Property | Value |
|----------|-------|
| Shape | [1, 10, 8400] |
| Format | [batch, features, detections] |
| Data Type | float32 |
| Features | 4 (xywh) + 6 (class scores) |

## Preprocessing at Runtime

Since only `div/255` is embedded in the NPU graph, you must perform these steps at runtime:

```python
import cv2
import numpy as np

def preprocess(img):
    # 1. Letterbox resize to 640x640
    h, w = img.shape[:2]
    r = min(640/h, 640/w)
    new_w, new_h = int(w*r), int(h*r)
    resized = cv2.resize(img, (new_w, new_h))
    
    # 2. Pad to 640x640
    dw, dh = (640-new_w)/2, (640-new_h)/2
    top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
    left, right = int(round(dw-0.1)), int(round(dw+0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, 
                                 cv2.BORDER_CONSTANT, value=(114,114,114))
    
    # 3. BGR to RGB
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    
    # 4. Return as uint8 NHWC
    return rgb.astype(np.uint8), r, (dw, dh)
```

## Postprocessing

```python
def postprocess(output, ratio, padding, orig_shape, conf_thresh=0.25):
    # Output: [1, 10, 8400] -> [8400, 10]
    det = output[0].T
    
    # Split boxes and scores
    boxes = det[:, :4]  # xywh center format
    scores = det[:, 4:]  # 6 class scores
    
    # Get max score and class
    max_scores = np.max(scores, axis=1)
    class_ids = np.argmax(scores, axis=1)
    
    # Filter by confidence
    mask = max_scores > conf_thresh
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]
    
    # Convert xywh to xyxy
    x_c, y_c, w, h = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    x1 = x_c - w/2
    y1 = y_c - h/2
    x2 = x_c + w/2
    y2 = y_c + h/2
    
    # Scale to original image
    dw, dh = padding
    r = ratio
    x1 = (x1 - dw) / r
    y1 = (y1 - dh) / r
    x2 = (x2 - dw) / r
    y2 = (y2 - dh) / r
    
    # Apply NMS
    boxes_xywh = np.stack([x1, y1, x2-x1, y2-y1], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(boxes_xywh, max_scores.tolist(), conf_thresh, 0.45)
    
    return [(int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]), 
             float(max_scores[i]), int(class_ids[i])) for i in indices.flatten()]
```

## Running as a Service

Create a systemd service for automatic startup:

```bash
sudo nano /etc/systemd/system/ball-detector.service
```

```ini
[Unit]
Description=Ball Detector Service
After=dxrt.service
Requires=dxrt.service

[Service]
Type=simple
User=deepx
WorkingDirectory=/home/deepx
Environment="PATH=/home/deepx/venv/bin:/usr/bin"
ExecStart=/home/deepx/venv/bin/python3 /home/deepx/ball_detector.py --model /tmp/kbest_opset21_v2.dxnn --camera 0
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable ball-detector.service
sudo systemctl start ball-detector.service
```

## Troubleshooting

### Camera not found

```bash
# List video devices
ls -la /dev/video*
v4l2-ctl --list-devices

# Try different camera indices
python3 ball_detector.py --camera 19  # or 20, 21, etc.
```

### Low confidence detections

- Ensure you're using RGB input (not BGR)
- Verify the model version has embedded `div/255` preprocessing
- Check lighting conditions

### Model loading fails

- Verify firmware version is 2.4.0+
- Check dxrt.service is running
- Ensure model file is not corrupted

### Out of memory

- Close other applications using the NPU
- Restart dxrt.service

## Performance Tips

1. **Use appropriate confidence threshold**: Start with 0.5 for production
2. **Resize input images**: Smaller source images process faster
3. **Batch processing**: Not supported in current version
4. **Optimize camera settings**: Lower resolution if real-time is critical
