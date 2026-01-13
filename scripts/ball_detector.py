#!/usr/bin/env python3
"""
Ball Detector - YOLO inference on DEEPX NPU with OpenCV camera stream
Model: kbest_opset21.dxnn (YOLOv11m for ball detection)
Input: images [1, 3, 640, 640] with letterbox preprocessing
Output: [1, 10, 8400] - xywh (4) + 6 class scores (center format)
Classes: {0: 'black ball', 1: 'blue ball', 2: 'green ball', 3: 'pink ball', 4: 'red ball', 5: 'yellow ball'}
"""

import os
os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH', None)

import cv2
import numpy as np
import time
import argparse
import sys

try:
    from dx_engine import InferenceEngine
    HAS_DX_ENGINE = True
except ImportError:
    print("Warning: dx_engine not available. Running in test mode.")
    HAS_DX_ENGINE = False

# Class names and colors for visualization
CLASS_NAMES = {
    0: 'black ball',
    1: 'blue ball', 
    2: 'green ball',
    3: 'pink ball',
    4: 'red ball',
    5: 'yellow ball'
}

CLASS_COLORS = {
    0: (50, 50, 50),       # black ball - dark gray for visibility
    1: (255, 100, 100),    # blue ball - light blue (BGR)
    2: (100, 255, 100),    # green ball - light green
    3: (255, 150, 255),    # pink ball - pink
    4: (100, 100, 255),    # red ball - light red (BGR)
    5: (100, 255, 255)     # yellow ball - yellow (BGR)
}

# Model input size
INPUT_SIZE = 640


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=False, scaleFill=False, scaleup=True, stride=32):
    """
    Resize and pad image while meeting stride-multiple constraints.
    Returns: letterboxed image, ratio, (dw, dh) padding
    """
    shape = img.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up
        r = min(r, 1.0)

    # Compute padding
    ratio = r, r  # width, height ratios
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:  # stretch
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    return img, ratio, (dw, dh)


def preprocess(img):
    """
    Preprocess image for YOLO inference with letterbox.
    Returns: RGB uint8 NHWC tensor, ratio, padding for coordinate scaling
    Note: The DXNN v2 model has div/255 embedded, so we pass uint8 directly.
    """
    # Letterbox resize
    img_letterbox, ratio, (dw, dh) = letterbox(img, new_shape=(INPUT_SIZE, INPUT_SIZE))
    
    # BGR to RGB (model expects RGB input)
    img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
    
    # Return as uint8 NHWC [1, 640, 640, 3] for dx_engine
    img_batch = np.expand_dims(img_rgb, axis=0).astype(np.uint8)
    
    # Ensure contiguous memory layout
    img_batch = np.ascontiguousarray(img_batch)
    
    return img_batch, ratio, (dw, dh)


def postprocess(output, ratio, padding, orig_shape, conf_thresh=0.25, iou_thresh=0.45):
    """
    Postprocess YOLO output with letterbox coordinate scaling.
    Output shape: [1, 10, 8400] where 10 = 4 (xywh center) + 6 (class scores)
    Returns: list of detections [(x1, y1, x2, y2, conf, class_id), ...]
    """
    # Output shape: [1, 10, 8400] -> transpose to [8400, 10]
    output = output[0].T  # [8400, 10]
    
    # Split into boxes and class scores
    boxes = output[:, :4]  # xywh center format
    class_scores = output[:, 4:]  # 6 class scores
    
    # Get max class score and class id for each detection
    max_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)
    
    # Filter by confidence threshold
    mask = max_scores > conf_thresh
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]
    
    if len(boxes) == 0:
        return []
    
    # Convert from center format (xywh) to corner format (xyxy)
    x_center, y_center, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = x_center - w / 2
    y1 = y_center - h / 2
    x2 = x_center + w / 2
    y2 = y_center + h / 2
    
    # Scale boxes back to original image coordinates
    dw, dh = padding
    r = ratio[0]  # ratio is same for width and height
    
    # Remove padding offset and scale
    x1 = (x1 - dw) / r
    y1 = (y1 - dh) / r
    x2 = (x2 - dw) / r
    y2 = (y2 - dh) / r
    
    # Clip to image bounds
    orig_h, orig_w = orig_shape[:2]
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
    
    if len(x1) == 0:
        return []
    
    # Apply NMS using OpenCV
    boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    indices = cv2.dnn.NMSBoxes(boxes_xywh, max_scores.tolist(), conf_thresh, iou_thresh)
    
    detections = []
    if len(indices) > 0:
        indices = indices.flatten() if hasattr(indices, 'flatten') else indices
        for i in indices:
            detections.append((int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i]), 
                             float(max_scores[i]), int(class_ids[i])))
    
    return detections


def nms(boxes, scores, iou_threshold):
    """
    Non-Maximum Suppression.
    """
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        if order.size == 1:
            break
            
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    
    return keep


def draw_detections(img, detections):
    """
    Draw bounding boxes and labels on image with colored backgrounds.
    """
    for (x1, y1, x2, y2, conf, class_id) in detections:
        color = CLASS_COLORS.get(class_id, (255, 255, 255))
        label = f"{CLASS_NAMES.get(class_id, 'unknown')} {conf:.2f}"
        
        # Draw box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        # Draw label with colored background
        (label_w, label_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, y1 - label_h - 8), (x1 + label_w + 4, y1), color, -1)
        
        # Label text (black for light backgrounds, white for dark)
        text_color = (0, 0, 0) if class_id in [1, 2, 3, 5] else (255, 255, 255)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    
    return img


class BallDetector:
    def __init__(self, model_path, conf_thresh=0.25, iou_thresh=0.45):
        self.model_path = model_path
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.engine = None
        self.output_shape = None
        
        # Load model
        if HAS_DX_ENGINE:
            print(f"Loading model: {model_path}")
            self.engine = InferenceEngine(model_path)
            
            # Get model info
            input_info = self.engine.get_input_tensors_info()
            output_info = self.engine.get_output_tensors_info()
            print(f"Input: {input_info}")
            print(f"Output: {output_info}")
            
            self.output_shape = output_info[0].get('shape', [1, 10, 8400])
            print("Model loaded successfully")
        else:
            print("Running in test mode (no NPU)")
    
    def detect(self, img):
        """
        Run detection on a single image.
        Returns: list of detections
        """
        orig_shape = img.shape
        
        # Preprocess - get RGB uint8 NHWC format for dx_engine
        input_tensor, ratio, padding = preprocess(img)
        
        # Run inference
        if self.engine is not None:
            # Input is already uint8 NHWC from preprocess
            input_data = input_tensor.flatten()
            outputs = self.engine.run([input_data])
            
            if outputs and len(outputs) > 0:
                output = np.frombuffer(outputs[0], dtype=np.float32)
                output = output.reshape(self.output_shape)
            else:
                output = np.zeros((1, 10, 8400), dtype=np.float32)
        else:
            # Test mode: return empty output
            output = np.zeros((1, 10, 8400), dtype=np.float32)
        
        # Postprocess
        detections = postprocess(output, ratio, padding, orig_shape, 
                                  self.conf_thresh, self.iou_thresh)
        
        return detections


def main():
    parser = argparse.ArgumentParser(description='Ball Detector with DEEPX NPU')
    parser.add_argument('--model', type=str, default='/tmp/kbest_opset21_v2.dxnn',
                        help='Path to DXNN model file')
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera index or RTSP URL')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45,
                        help='IOU threshold for NMS')
    parser.add_argument('--show', action='store_true',
                        help='Show video window (requires display)')
    parser.add_argument('--save', type=str, default=None,
                        help='Save output video to file')
    args = parser.parse_args()
    
    # Initialize detector
    detector = BallDetector(args.model, args.conf, args.iou)
    
    # Open camera
    print(f"Opening camera: {args.camera}")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"Camera resolution: {width}x{height} @ {fps}fps")
    
    # Video writer
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))
    
    # Processing loop
    frame_count = 0
    start_time = time.time()
    
    print("Starting inference loop... Press Ctrl+C to stop")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of stream")
                break
            
            # Run detection
            t0 = time.time()
            detections = detector.detect(frame)
            inference_time = (time.time() - t0) * 1000
            
            # Draw detections
            frame = draw_detections(frame, detections)
            
            # Draw FPS and inference time
            frame_count += 1
            elapsed = time.time() - start_time
            fps_actual = frame_count / elapsed if elapsed > 0 else 0
            info_text = f"FPS: {fps_actual:.1f} | Inference: {inference_time:.1f}ms | Detections: {len(detections)}"
            cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Print detection info
            if detections:
                for det in detections:
                    x1, y1, x2, y2, conf, class_id = det
                    print(f"[{CLASS_NAMES[class_id]}] conf={conf:.2f} box=({x1},{y1},{x2},{y2})")
            
            # Save frame
            if writer:
                writer.write(frame)
            
            # Show frame
            if args.show:
                cv2.imshow('Ball Detector', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    finally:
        cap.release()
        if writer:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        
        print(f"\nProcessed {frame_count} frames in {elapsed:.1f}s ({fps_actual:.1f} FPS)")


if __name__ == '__main__':
    main()
