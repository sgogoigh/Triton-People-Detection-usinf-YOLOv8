import cv2
import numpy as np
import requests

URL = "http://localhost:8000/v2/models/yolo_people/infer"

CONF_THRES = 0.25
IOU_THRES  = 0.45
INPUT_SIZE = 640

# ----------------------------
# Letterbox (YOLO-style)
# ----------------------------
def letterbox(im, new_shape=(640,640), color=(114,114,114), auto=False, scaleFill=False, scaleup=True):
    shape = im.shape[:2]  # h,w
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)

    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # w,h
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return im, r, (dw, dh)

# ----------------------------
# NMS
# ----------------------------
def nms(boxes, scores, iou_thres=0.45):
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

# ----------------------------
# Decode Triton output
# output: [1,5,8400] = cx,cy,w,h,score
# ----------------------------
def decode(output):
    y = output[0]  # [5,8400]
    cx, cy, w, h, score = y[0], y[1], y[2], y[3], y[4]

    x1 = cx - w/2
    y1 = cy - h/2
    x2 = cx + w/2
    y2 = cy + h/2

    boxes = np.stack([x1,y1,x2,y2], axis=1)  # [8400,4]
    scores = score
    return boxes, scores

# ----------------------------
# Main
# ----------------------------
def main(img_path):
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise RuntimeError(f"Could not read image: {img_path}")

    # letterbox + normalize
    img, r, (dw, dh) = letterbox(img0, (INPUT_SIZE, INPUT_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = img_rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2,0,1))[None, ...]  # [1,3,640,640]

    payload = {
        "inputs": [{
            "name": "images",
            "shape": list(x.shape),
            "datatype": "FP32",
            "data": x.flatten().tolist()
        }],
        "outputs": [{"name": "output0"}]
    }

    rqs = requests.post(URL, json=payload)
    rqs.raise_for_status()
    out = rqs.json()["outputs"][0]

    y = np.array(out["data"], dtype=np.float32).reshape(out["shape"])  # [1,5,8400]

    boxes, scores = decode(y)

    # confidence filter
    mask = scores > CONF_THRES
    boxes_f = boxes[mask]
    scores_f = scores[mask]

    print("Total preds:", boxes.shape[0])
    print("Above conf:", boxes_f.shape[0])

    if len(scores_f) == 0:
        print("No detections. Try lowering CONF_THRES.")
        return

    keep = nms(boxes_f, scores_f, IOU_THRES)
    boxes_n = boxes_f[keep]
    scores_n = scores_f[keep]

    # map boxes back to original image space
    # undo letterbox padding and scaling
    boxes_n[:, [0,2]] -= dw
    boxes_n[:, [1,3]] -= dh
    boxes_n /= r

    h0, w0 = img0.shape[:2]
    boxes_n[:,0] = np.clip(boxes_n[:,0], 0, w0)
    boxes_n[:,1] = np.clip(boxes_n[:,1], 0, h0)
    boxes_n[:,2] = np.clip(boxes_n[:,2], 0, w0)
    boxes_n[:,3] = np.clip(boxes_n[:,3], 0, h0)

    # draw
    out_img = img0.copy()
    order = scores_n.argsort()[::-1]

    print("\nTop detections:")
    for idx in order[:20]:
        b = boxes_n[idx].astype(int)
        s = float(scores_n[idx])
        print(f"score={s:.3f} box={b.tolist()}")

        cv2.rectangle(out_img, (b[0], b[1]), (b[2], b[3]), (0,255,0), 2)
        cv2.putText(out_img, f"person {s:.2f}", (b[0], max(0,b[1]-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    save_path = "/workspace/yolo_people_triton/4_triton/result.jpg"
    cv2.imwrite(save_path, out_img)
    print(f"\n✅ Saved annotated result: {save_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python inference_test_image.py <image_path>")
        sys.exit(1)
    main(sys.argv[1])