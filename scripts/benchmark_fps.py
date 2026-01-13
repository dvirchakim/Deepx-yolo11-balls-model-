#!/usr/bin/env python3
"""Benchmark FPS for DXNN model inference on multiple images"""
import cv2
import numpy as np
import time
import os
import glob
from dx_engine import InferenceEngine

CLASS_NAMES = {0: 'black ball', 1: 'blue ball', 2: 'green ball', 3: 'pink ball', 4: 'red ball', 5: 'yellow ball'}

def letterbox(img, new_shape=(640, 640), color=(114, 114, 114)):
    """Letterbox resize"""
    h, w = img.shape[:2]
    r = min(new_shape[0]/h, new_shape[1]/w)
    new_w, new_h = int(w*r), int(h*r)
    resized = cv2.resize(img, (new_w, new_h))
    dw, dh = (new_shape[1]-new_w)/2, (new_shape[0]-new_h)/2
    top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
    left, right = int(round(dw-0.1)), int(round(dw+0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)

def preprocess(img):
    """Preprocess image for inference"""
    padded, ratio, padding = letterbox(img)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.uint8).flatten(), ratio, padding

def postprocess(output, conf_thresh=0.5):
    """Quick postprocess to count detections"""
    det = output[0].T
    scores = np.max(det[:, 4:], axis=1)
    return np.sum(scores > conf_thresh)

# Load model
print("Loading model...")
model_path = "/tmp/kbest_opset21_v2.dxnn"
engine = InferenceEngine(model_path)
print(f"Model loaded: {model_path}")

# Get all images
image_dir = "/tmp/images_benchmark/images"
image_files = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
print(f"Found {len(image_files)} images")

if len(image_files) == 0:
    print("No images found!")
    exit(1)

# Warmup
print("\nWarming up (5 iterations)...")
img = cv2.imread(image_files[0])
inp, _, _ = preprocess(img)
for _ in range(5):
    engine.run([inp])
print("Warmup complete")

# Benchmark
print(f"\nRunning benchmark on {len(image_files)} images...")
num_iterations = 3  # Run multiple times for better average

total_times = []
preprocess_times = []
inference_times = []
postprocess_times = []

for iteration in range(num_iterations):
    print(f"\n--- Iteration {iteration+1}/{num_iterations} ---")
    
    for img_path in image_files:
        img = cv2.imread(img_path)
        
        # Preprocess
        t0 = time.perf_counter()
        inp, ratio, padding = preprocess(img)
        t1 = time.perf_counter()
        
        # Inference
        outputs = engine.run([inp])
        t2 = time.perf_counter()
        
        # Postprocess
        output = np.frombuffer(outputs[0], dtype=np.float32).reshape(1, 10, 8400)
        num_det = postprocess(output)
        t3 = time.perf_counter()
        
        preprocess_times.append(t1 - t0)
        inference_times.append(t2 - t1)
        postprocess_times.append(t3 - t2)
        total_times.append(t3 - t0)
        
        print(f"  {os.path.basename(img_path)}: {(t3-t0)*1000:.1f}ms (pre:{(t1-t0)*1000:.1f} inf:{(t2-t1)*1000:.1f} post:{(t3-t2)*1000:.1f}) det:{num_det}")

# Calculate statistics
print("\n" + "="*60)
print("BENCHMARK RESULTS")
print("="*60)

avg_preprocess = np.mean(preprocess_times) * 1000
avg_inference = np.mean(inference_times) * 1000
avg_postprocess = np.mean(postprocess_times) * 1000
avg_total = np.mean(total_times) * 1000

min_total = np.min(total_times) * 1000
max_total = np.max(total_times) * 1000
std_total = np.std(total_times) * 1000

fps = 1.0 / np.mean(total_times)
fps_inference_only = 1.0 / np.mean(inference_times)

print(f"\nTotal images processed: {len(image_files) * num_iterations}")
print(f"\nTiming breakdown (average):")
print(f"  Preprocess:  {avg_preprocess:.2f} ms")
print(f"  Inference:   {avg_inference:.2f} ms")
print(f"  Postprocess: {avg_postprocess:.2f} ms")
print(f"  Total:       {avg_total:.2f} ms")
print(f"\nTotal time statistics:")
print(f"  Min: {min_total:.2f} ms")
print(f"  Max: {max_total:.2f} ms")
print(f"  Std: {std_total:.2f} ms")
print(f"\nFPS:")
print(f"  End-to-end:     {fps:.1f} FPS")
print(f"  Inference only: {fps_inference_only:.1f} FPS")
print("="*60)
