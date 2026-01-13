#!/usr/bin/env python3
"""Test inference on a single image"""
import cv2
import numpy as np
from dx_engine import InferenceEngine

CLASS_NAMES = {0: 'black ball', 1: 'blue ball', 2: 'green ball', 3: 'pink ball', 4: 'red ball', 5: 'yellow ball'}

# BGR colors for each class (matching the ball colors)
CLASS_COLORS = {
    0: (50, 50, 50),       # black ball - dark gray for visibility
    1: (255, 100, 100),    # blue ball - light blue (BGR)
    2: (100, 255, 100),    # green ball - light green
    3: (255, 150, 255),    # pink ball - pink
    4: (100, 100, 255),    # red ball - light red (BGR)
    5: (100, 255, 255)     # yellow ball - yellow (BGR)
}

# Load image
img = cv2.imread("/tmp/frame_000185.jpg")
print(f"Image shape: {img.shape}")
orig_h, orig_w = img.shape[:2]

# Load model
e = InferenceEngine("/tmp/kbest_opset21_v2.dxnn")
print("Model loaded")

# Letterbox preprocessing
r = min(640/orig_h, 640/orig_w)
new_w, new_h = int(orig_w*r), int(orig_h*r)
resized = cv2.resize(img, (new_w, new_h))
dw, dh = (640-new_w)/2, (640-new_h)/2
top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
left, right = int(round(dw-0.1)), int(round(dw+0.1))
padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,114,114))

# Convert BGR to RGB for model input
padded_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)

# Run inference
inp = padded_rgb.astype(np.uint8).flatten()
out = e.run([inp])
output = np.frombuffer(out[0], dtype=np.float32).reshape(1, 10, 8400)

# Postprocess
det = output[0].T  # [8400, 10]
boxes = det[:, :4]  # xywh center
scores_all = det[:, 4:]  # 6 classes
max_scores = np.max(scores_all, axis=1)
class_ids = np.argmax(scores_all, axis=1)

# Filter by confidence
conf_thresh = 0.25
mask = max_scores > conf_thresh
boxes = boxes[mask]
max_scores = max_scores[mask]
class_ids = class_ids[mask]

print(f"Detections above {conf_thresh}: {len(boxes)}")

if len(boxes) > 0:
    # Convert xywh to xyxy
    x_c, y_c, w, h = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    x1 = x_c - w/2
    y1 = y_c - h/2
    x2 = x_c + w/2
    y2 = y_c + h/2
    
    # Scale back to original
    x1 = (x1 - dw) / r
    y1 = (y1 - dh) / r
    x2 = (x2 - dw) / r
    y2 = (y2 - dh) / r
    
    # Clip
    x1 = np.clip(x1, 0, orig_w)
    y1 = np.clip(y1, 0, orig_h)
    x2 = np.clip(x2, 0, orig_w)
    y2 = np.clip(y2, 0, orig_h)
    
    # Filter out edge detections (in padding area) and tiny boxes
    min_box_size = 10
    valid = (
        (x1 > 5) & (y1 > 5) & 
        (x2 < orig_w - 5) & (y2 < orig_h - 5) &
        ((x2 - x1) > min_box_size) & ((y2 - y1) > min_box_size)
    )
    x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
    max_scores, class_ids = max_scores[valid], class_ids[valid]
    
    # NMS
    boxes_xywh = np.stack([x1, y1, x2-x1, y2-y1], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(boxes_xywh, max_scores.tolist(), conf_thresh, 0.45)
    
    if len(indices) > 0:
        indices = indices.flatten()
        print(f"After NMS: {len(indices)} detections")
        
        for i in indices:
            cls = CLASS_NAMES.get(class_ids[i], "unknown")
            print(f"  {cls}: conf={max_scores[i]:.3f} box=({int(x1[i])},{int(y1[i])},{int(x2[i])},{int(y2[i])})")
        
        # Draw and save
        for i in indices:
            cls_id = class_ids[i]
            color = CLASS_COLORS.get(cls_id, (255, 255, 255))
            bx1, by1, bx2, by2 = int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])
            
            # Draw box
            cv2.rectangle(img, (bx1, by1), (bx2, by2), color, 2)
            
            # Draw label with colored background
            label = f"{CLASS_NAMES.get(cls_id, 'unk')} {max_scores[i]:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Label background
            cv2.rectangle(img, (bx1, by1 - label_h - 8), (bx1 + label_w + 4, by1), color, -1)
            
            # Label text (black for light backgrounds, white for dark)
            text_color = (0, 0, 0) if cls_id in [1, 2, 3, 5] else (255, 255, 255)
            cv2.putText(img, label, (bx1 + 2, by1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        cv2.imwrite("/tmp/result.jpg", img)
        print("Saved result to /tmp/result.jpg")
else:
    print("No detections found")
