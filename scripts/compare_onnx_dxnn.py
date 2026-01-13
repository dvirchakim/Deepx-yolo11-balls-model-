#!/usr/bin/env python3
"""Compare ONNX vs DXNN output to verify compilation correctness"""
import cv2
import numpy as np

# Load image
img = cv2.imread("/tmp/frame_000185.jpg")
orig_h, orig_w = img.shape[:2]
print(f"Image: {orig_w}x{orig_h}")

# Letterbox preprocessing
r = min(640/orig_h, 640/orig_w)
new_w, new_h = int(orig_w*r), int(orig_h*r)
resized = cv2.resize(img, (new_w, new_h))
dw, dh = (640-new_w)/2, (640-new_h)/2
top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
left, right = int(round(dw-0.1)), int(round(dw+0.1))
padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114,114,114))

print(f"Letterbox: ratio={r:.4f}, padding=({dw:.1f}, {dh:.1f})")

# --- ONNX Inference ---
print("\n=== ONNX Model ===")
try:
    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/kbest_opset21.onnx")
    input_name = sess.get_inputs()[0].name
    print(f"ONNX input name: {input_name}, shape: {sess.get_inputs()[0].shape}")
    
    # ONNX expects NCHW float32 normalized
    inp_onnx = padded.astype(np.float32) / 255.0
    inp_onnx = inp_onnx.transpose(2, 0, 1)  # HWC -> CHW
    inp_onnx = np.expand_dims(inp_onnx, 0)  # Add batch: [1, 3, 640, 640]
    
    onnx_out = sess.run(None, {input_name: inp_onnx})[0]
    print(f"ONNX output shape: {onnx_out.shape}")
    
    det_onnx = onnx_out[0]  # [10, 8400]
    print(f"ONNX class scores range: {det_onnx[4:].min():.4f} to {det_onnx[4:].max():.4f}")
    
    # Top detections
    scores_onnx = np.max(det_onnx[4:], axis=0)
    top_idx = np.argsort(scores_onnx)[-5:][::-1]
    print("ONNX Top 5:")
    for idx in top_idx:
        x, y, w, h = det_onnx[0, idx], det_onnx[1, idx], det_onnx[2, idx], det_onnx[3, idx]
        cls_id = np.argmax(det_onnx[4:, idx])
        conf = det_onnx[4 + cls_id, idx]
        print(f"  xy=({x:.1f},{y:.1f}) wh=({w:.1f},{h:.1f}) cls={cls_id} conf={conf:.4f}")
except Exception as e:
    print(f"ONNX error: {e}")

# --- DXNN Inference ---
print("\n=== DXNN Model (uint8 NHWC - current) ===")
try:
    from dx_engine import InferenceEngine
    engine = InferenceEngine("/tmp/kbest_opset21_v2.dxnn")
    
    input_info = engine.get_input_tensors_info()
    print(f"DXNN input info: {input_info}")
    
    # DXNN expects NHWC uint8
    inp_dxnn = padded.astype(np.uint8).flatten()
    dxnn_out = engine.run([inp_dxnn])
    dxnn_out = np.frombuffer(dxnn_out[0], dtype=np.float32).reshape(1, 10, 8400)
    print(f"DXNN output shape: {dxnn_out.shape}")
    
    det_dxnn = dxnn_out[0]  # [10, 8400]
    print(f"DXNN class scores range: {det_dxnn[4:].min():.4f} to {det_dxnn[4:].max():.4f}")
    
    # Top detections
    scores_dxnn = np.max(det_dxnn[4:], axis=0)
    top_idx = np.argsort(scores_dxnn)[-5:][::-1]
    print("DXNN Top 5:")
    for idx in top_idx:
        x, y, w, h = det_dxnn[0, idx], det_dxnn[1, idx], det_dxnn[2, idx], det_dxnn[3, idx]
        cls_id = np.argmax(det_dxnn[4:, idx])
        conf = det_dxnn[4 + cls_id, idx]
        print(f"  xy=({x:.1f},{y:.1f}) wh=({w:.1f},{h:.1f}) cls={cls_id} conf={conf:.4f}")
        
    # Try with RGB instead of BGR
    print("\n=== DXNN Model (RGB uint8) ===")
    padded_rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    inp_dxnn_rgb = padded_rgb.astype(np.uint8).flatten()
    dxnn_out_rgb = engine.run([inp_dxnn_rgb])
    dxnn_out_rgb = np.frombuffer(dxnn_out_rgb[0], dtype=np.float32).reshape(1, 10, 8400)
    det_dxnn_rgb = dxnn_out_rgb[0]
    print(f"DXNN RGB class scores range: {det_dxnn_rgb[4:].min():.4f} to {det_dxnn_rgb[4:].max():.4f}")
    scores_rgb = np.max(det_dxnn_rgb[4:], axis=0)
    top_idx_rgb = np.argsort(scores_rgb)[-5:][::-1]
    print("DXNN RGB Top 5:")
    for idx in top_idx_rgb:
        x, y, w, h = det_dxnn_rgb[0, idx], det_dxnn_rgb[1, idx], det_dxnn_rgb[2, idx], det_dxnn_rgb[3, idx]
        cls_id = np.argmax(det_dxnn_rgb[4:, idx])
        conf = det_dxnn_rgb[4 + cls_id, idx]
        print(f"  xy=({x:.1f},{y:.1f}) wh=({w:.1f},{h:.1f}) cls={cls_id} conf={conf:.4f}")
        
except Exception as e:
    import traceback
    print(f"DXNN error: {e}")
    traceback.print_exc()
