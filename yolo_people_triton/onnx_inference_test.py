# ONNX Inference Test
import cv2
import numpy as np
import onnxruntime as ort
from glob import glob
import time

onnx_path = "/workspace/yolo_people_triton/3_export/onnx/yolo_people_dynamic.onnx"
img_dir = "/workspace/yolo_people_triton/1_data/coco_person_yolo/images/val"

imgs = sorted(glob(img_dir + "/*.jpg"))[:8]
assert len(imgs) >= 4

def preprocess(p):
    im = cv2.imread(p)
    im = cv2.resize(im, (640, 640))
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = im.astype(np.float32) / 255.0
    im = np.transpose(im, (2, 0, 1))  # CHW
    return im

providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
sess = ort.InferenceSession(onnx_path, providers=providers)
input_name = sess.get_inputs()[0].name

# batch=1
x1 = np.expand_dims(preprocess(imgs[0]), 0)
t0 = time.time()
y1 = sess.run(None, {input_name: x1})
t1 = time.time()

# batch=4
x4 = np.stack([preprocess(p) for p in imgs[:4]], axis=0)
t2 = time.time()
y4 = sess.run(None, {input_name: x4})
t3 = time.time()

print("✅ ONNX Runtime providers:", sess.get_providers())
print("✅ Batch=1 input:", x1.shape, "time:", (t1-t0)*1000, "ms")
print("✅ Batch=4 input:", x4.shape, "time:", (t3-t2)*1000, "ms")

# Print output shapes
print("Outputs:")
for i, o in enumerate(y1):
    print("  batch=1 out", i, "shape:", np.array(o).shape)
for i, o in enumerate(y4):
    print("  batch=4 out", i, "shape:", np.array(o).shape)