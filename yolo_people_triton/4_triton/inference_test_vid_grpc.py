import cv2
import numpy as np
import time

import tritonclient.grpc as grpcclient
from tritonclient.grpc import InferInput, InferRequestedOutput

MODEL_NAME = "yolo_people"
TRITON_URL = "localhost:9001"   # your server is on 9001 now
INPUT_SIZE = 640

CONF_THRES = 0.25
IOU_THRES  = 0.45


# Resizing
def letterbox(im, new_shape=(640,640), color=(114,114,114), scaleup=True):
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


# NMS
def nms(boxes, scores, iou_thres=0.45):
    if len(boxes) == 0:
        return []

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


# Decode output0 = [1,5,8400]
def decode(output):
    y = output[0]  # [5,8400]
    cx, cy, w, h, score = y[0], y[1], y[2], y[3], y[4]

    x1 = cx - w/2
    y1 = cy - h/2
    x2 = cx + w/2
    y2 = cy + h/2

    boxes = np.stack([x1, y1, x2, y2], axis=1)  # [8400,4]
    scores = score
    return boxes, scores


class TritonYOLOClient:
    def __init__(self, url=TRITON_URL, model_name=MODEL_NAME):
        self.client = grpcclient.InferenceServerClient(url=url)
        self.model_name = model_name

        # reusable handles (avoid re-alloc each frame)
        self.out = InferRequestedOutput("output0")

    def infer(self, img_bgr):
        img_lb, r, (dw, dh) = letterbox(img_bgr, (INPUT_SIZE, INPUT_SIZE))

        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        x = img_rgb.astype(np.float32) / 255.0
        x = np.transpose(x, (2,0,1))[None, ...]  # [1,3,640,640]

        inp = InferInput("images", x.shape, "FP32")
        inp.set_data_from_numpy(x)  # ✅ binary transfer, no JSON/tolist

        result = self.client.infer(self.model_name, inputs=[inp], outputs=[self.out])
        y = result.as_numpy("output0")  # shape [1,5,8400], FP32

        boxes, scores = decode(y)

        mask = scores > CONF_THRES
        boxes_f = boxes[mask]
        scores_f = scores[mask]

        if len(scores_f) == 0:
            return [], [], r, dw, dh

        keep = nms(boxes_f, scores_f, IOU_THRES)
        boxes_n = boxes_f[keep]
        scores_n = scores_f[keep]

        return boxes_n, scores_n, r, dw, dh


def run_video(video_path, out_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-3:
        fps = 30.0

    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w0, h0))

    triton = TritonYOLOClient()

    frame_id = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start = time.time()

        boxes, scores, r, dw, dh = triton.infer(frame)

        # map back to original coords
        if len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, [0,2]] -= dw
            boxes[:, [1,3]] -= dh
            boxes /= r

            boxes[:,0] = np.clip(boxes[:,0], 0, w0)
            boxes[:,1] = np.clip(boxes[:,1], 0, h0)
            boxes[:,2] = np.clip(boxes[:,2], 0, w0)
            boxes[:,3] = np.clip(boxes[:,3], 0, h0)

            for b, s in zip(boxes.astype(int), scores):
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), (0,255,0), 2)
                cv2.putText(frame, f"person {float(s):.2f}",
                            (b[0], max(0, b[1] - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        infer_ms = (time.time() - start) * 1000
        cv2.putText(frame, f"Triton infer: {infer_ms:.1f} ms",
                    (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        writer.write(frame)

        frame_id += 1
        if frame_id % 30 == 0:
            elapsed = time.time() - t0
            print(f"[{frame_id}] avg fps: {frame_id/elapsed:.2f}")

    cap.release()
    writer.release()
    print(f"\n✅ Saved annotated video: {out_path}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python inference_test_vid_grpc.py <input_video>")
        sys.exit(1)

    inp = sys.argv[1]
    out = "/workspace/yolo_people_triton/4_triton/result_demo_grpc.mp4"
    run_video(inp, out)