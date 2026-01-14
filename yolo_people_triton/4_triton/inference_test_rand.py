import numpy as np, requests

URL = "http://localhost:8000/v2/models/yolo_people/infer"

CONF_THRES = 0.30
IOU_THRES  = 0.45

def nms(boxes, scores, iou_thres=0.45):
    # boxes: [N,4] xyxy
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)

        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]

    return keep

# dummy input (random image)
x = np.random.rand(1,3,640,640).astype(np.float32)

payload = {
  "inputs": [{
    "name": "images",
    "shape": list(x.shape),
    "datatype": "FP32",
    "data": x.flatten().tolist()
  }],
  "outputs": [{"name": "output0"}]
}

r = requests.post(URL, json=payload)
r.raise_for_status()
out = r.json()["outputs"][0]

y = np.array(out["data"], dtype=np.float32).reshape(out["shape"])  # [1,5,8400]
y = y[0]  # [5,8400]

cx, cy, w, h, score = y[0], y[1], y[2], y[3], y[4]

# convert cxcywh -> xyxy
x1 = cx - w/2
y1 = cy - h/2
x2 = cx + w/2
y2 = cy + h/2

boxes = np.stack([x1,y1,x2,y2], axis=1)   # [8400,4]
scores = score

# filter by confidence
mask = scores > CONF_THRES
boxes_f = boxes[mask]
scores_f = scores[mask]

print("Total preds:", boxes.shape[0])
print("Above conf:", boxes_f.shape[0])

if boxes_f.shape[0] == 0:
    print("No detections (random input). Try with a real preprocessed image input.")
    raise SystemExit

keep = nms(boxes_f, scores_f, IOU_THRES)
boxes_n = boxes_f[keep]
scores_n = scores_f[keep]

# sort again
order = scores_n.argsort()[::-1]
boxes_n = boxes_n[order]
scores_n = scores_n[order]

print("\nTop detections after NMS:")
for i in range(min(10, len(scores_n))):
    b = boxes_n[i]
    s = scores_n[i]
    print(f"{i:02d} score={s:.3f} box=[{b[0]:.1f},{b[1]:.1f},{b[2]:.1f},{b[3]:.1f}]")