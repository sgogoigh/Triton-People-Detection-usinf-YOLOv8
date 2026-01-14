# 1) Initial environment constraints (Runpod + container reality)

## 1.1 Runpod is not “just a normal server”

Runpod GPU pods have several constraints that bite you when trying to run Triton/TensorRT:

###  Constraint A: GPU exposed through host drivers

Your container gets the GPU via NVIDIA container runtime.
That means **your container libraries must match** the GPU driver + CUDA runtime versions.

If you ship a Triton or TensorRT build that expects older/newer CUDA/TensorRT, you get:

* `cuda init failure`
* `plan not compatible`
* segmentation faults (common with runtime mismatch)
* plugin registry failures

###  Constraint B: container image may have things already running

Runpod base images often include background services:

* nginx (common!)
* random agent processes
* port usage conflicts
* firewalling / port restrictions

We later found this exact issue:
- `nginx` was already listening on port **8001**, which prevented Triton’s gRPC server from binding.

---

## 1.2 GPU specifics mattered heavily

```
Device 0: NVIDIA GeForce RTX 5090
Compute Capability: 12.0
SMs: 170
Device Global Memory: 32120 MiB
Driver 570.124.06
CUDA Version: 12.8
```

###  Why these specs mattered

This is not a “generic GPU”.
Compute capability **12.0** means:

* It’s extremely new (Blackwell / next-gen)
* It requires new enough:

  * CUDA runtime
  * NVIDIA driver
  * TensorRT that supports CC 12.0 properly
* Some older Triton/TensorRT builds can technically start, but you’ll see compatibility weirdness.

So from the beginning, the system was “high performance”, but also **high sensitivity to version mismatches**.

---

# 2) Triton “RootFS / OCI style” setup

You were running Triton not from a standard `docker run nvcr.io/nvidia/tritonserver` flow, but from a local extracted rootfs:

# 3) Failure #1 — “unable to find backend library for backend 'tensorrt'”

## 3.1 Symptom

Triton tried to load your model and failed:

```
failed to load 'yolo_people' version 1:
Invalid argument: unable to find backend library for backend 'tensorrt'
```

This happened even though your model config was valid and plan existed.

## 3.2 Why it happened

Even though the backend exists on disk, Triton wasn’t scanning the right backend directory path.

Triton uses:

* default backend directory: `/opt/tritonserver/backends`
  But since you were running from a rootfs in `/workspace/...`, Triton’s internal default did not resolve correctly to your extracted path.

So it couldn’t locate:

```
.../backends/tensorrt/libtriton_tensorrt.so
```

## 3.3 Diagnosis step

You checked:

```bash
find $TRITON_ROOT -maxdepth 4 -type f -name "libtriton_tensorrt.so"
```

and confirmed it exists:

```
/workspace/.../opt/tritonserver/backends/tensorrt/libtriton_tensorrt.so
```

So we knew:
✅ backend file exists
❌ Triton not configured to look there

## 3.4 Fix

You launched Triton with:

```bash
--backend-directory=$TRITON_ROOT/opt/tritonserver/backends
```

This was correct, and it immediately resolved backend discovery.

✅ This was the first major unblock.

---

# 4) Failure #2 — TensorRT engine `.plan` not compatible with Triton’s TensorRT

Once Triton could load the TensorRT backend library, the next failure happened:

## 4.1 Symptom

```
IRuntime::deserializeCudaEngine:
Error Code 6: API Usage Error
(The engine plan file is not compatible with this version of TensorRT,
expecting library version 10.8.0.43 got ....)
```

This is *the classic TensorRT engine mismatch*.

## 4.2 What this means (in detail)

A `.plan` file is **not portable** like ONNX.

It is tied to:

* TensorRT major version
* TensorRT minor / patch version
* GPU architecture support
* sometimes even driver/toolchain specifics
* plugin registry state

So your engine was built using TensorRT **10.8.0.43**
but Triton inside your rootfs used TensorRT runtime **10.9.0**.

Even if 10.9 is “newer”, TensorRT does not guarantee forward/backward compatibility for serialized engines unless built with “version compatible” options (and even then, it’s not always safe).

So Triton failed to deserialize the plan.

- Root cause: plan compiled with TRT 10.8, runtime expects 10.9.

---

# 5) Attempted fix path — downgrade system TensorRT to 10.8 via apt

## 5.1 What you tried

You checked the repo:

```bash
apt-cache madison tensorrt | grep 10.8
```

Found:

```
tensorrt | 10.8.0.43-1+cuda12.8
```

Then attempted:

```bash
apt-get install -y --allow-downgrades tensorrt=10.8.0.43-1+cuda12.8 ...
```

## 5.2 Why it failed

Apt returned:

```
tensorrt depends on libnvinfer-dev (= 10.8.0.43-1+cuda12.8) but not installed
... held broken packages
```

### Explanation

The `tensorrt` meta-package pulls in a huge set of *dev dependencies*:

* libnvinfer-dev
* libnvinfer-plugin-dev
* parser dev packages
* samples
* python3-libnvinfer-dev

On minimal containers (especially runpod ones), this tends to break because:

* some packages are pinned
* repo metadata mismatch
* base image uses a slightly different Ubuntu variant
* dependencies conflict with already installed TRT 10.9 components

So the “downgrade system TensorRT” approach was painful and blocked.

- We abandoned it as the primary solution.

---

# 6) Correct fix path — rebuild the TensorRT engine using the runtime you are deploying with

Instead of forcing the runtime to match the engine, you do the correct production approach:

*** build the engine in the same environment where it will run.***

So you rebuilt the engine with the installed TRT version:

From your output:

```
TensorRT version: 10.8.0
```

You ran:

```bash
trtexec \
  --onnx=.../yolo_people_dynamic.onnx \
  --saveEngine=.../model.plan \
  --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:16x3x640x640 \
  --memPoolSize=workspace:4096M \
  --builderOptimizationLevel=5
```

It succeeded:

```
&&&& PASSED TensorRT.trtexec ...
```

Engine saved:

```
12M model.plan
```

### Why this solved the plan mismatch

Because now:

* engine built with TRT 10.8
* Triton backend runtime uses TRT 10.8
  So deserialization succeeded.

---

# 8) Triton started READY, then crashed on GRPC port 8001

## 8.1 Symptom

After model READY, Triton tried to start gRPC and died:

```
failed to start GRPC service:
Socket '0.0.0.0:8001' already in use
```

## 8.2 Diagnosis

You checked:

```bash
ss -ltnp | grep ':8001'
```

Output:

```
LISTEN ... 0.0.0.0:8001 users:(("nginx",pid=51,fd=8))
```

*** nginx was already using the port inside the container.***

This is a **runpod base image issue**: nginx or some service is running by default.

## 8.3 Fix

Change gRPC port:

```bash
--grpc-port=9001
```

Then Triton started fully:

```
Started GRPCInferenceService at 0.0.0.0:9001
Started HTTPService at 0.0.0.0:8000
Started Metrics Service at 0.0.0.0:8002
```

Final port map:

* HTTP inference: 8000
* gRPC inference: 9001
* metrics: 8002

---

# 9) Triton health + metadata validation

You verified server health:

```bash
curl -i localhost:8000/v2/health/ready
curl -i localhost:8000/v2/health/live
```

Both returned HTTP 200 OK.

Then you hit model metadata:

```bash
curl -s localhost:8000/v2/models/yolo_people
```

Returned:

```json
{
  "name":"yolo_people",
  "versions":["1"],
  "platform":"tensorrt_plan",
  "inputs":[{"name":"images","datatype":"FP32","shape":[-1,3,640,640]}],
  "outputs":[{"name":"output0","datatype":"FP32","shape":[-1,5,8400]}]
}
```

- That proved the model is alive, loaded, and ready.

---

# 12) Video demo pipeline (inference_test_vid.py)

You then ran:

```bash
python inference_test_vid.py sample_vid1.mp4
```

and got:

```
avg fps: ~1.56
```

This looked shocking because you’re on an RTX 5090.
So why was FPS so low?

---

# 13) Why FPS was extremely low (Root causes)

Your GPU utilization from nvidia-smi:

```
GPU-Util: 1%
tritonserver: 842MiB
```

So inference itself was not saturating GPU at all.

That means:

- The bottleneck was not TensorRT
- The bottleneck was Python + CPU pipeline

---

## 13.1 The script’s architecture is inefficient per frame

Each frame:

1. OpenCV reads frame (CPU)
2. letterbox resize (CPU heavy)
3. cvtColor (CPU)
4. normalize float32 (CPU)
5. transpose to NCHW (CPU)
6. flatten → `.tolist()` (!! extremely expensive)
7. JSON serialize huge array (very expensive)
8. HTTP POST request (slow overhead)
9. server parses JSON (slow)
10. returns JSON (slow)
11. Python parses JSON into numpy
12. decode + NMS loops in Python
13. draw boxes (CPU)
14. mp4 write (CPU heavy)

That pipeline is almost worst-case throughput.

### The #1 killer: `.tolist()` + JSON inference

You are converting ~1.2 million floats every frame into Python objects.
That alone can cap you at ~1–3 FPS.

So that’s exactly why you saw ~1.56 FPS.

---

# 14) First major FPS fix approach

To get speed, you need:

- gRPC instead of HTTP JSON
- binary tensor transfer instead of JSON floats
- batch frames so Triton can use dynamic batching
- reduce Python overhead and postprocessing cost

We also expected Triton dynamic batching to help, but only if requests arrive fast enough.

---

# 15) “Batch script” attempt and failure

You tried the faster script:

```bash
python inference_test_vid_batch.py ...
```

It crashed with:

```
TypeError: InferenceServerClient.async_infer() missing 1 required positional argument: 'callback'
```

### Explanation
Triton’s Python gRPC client `async_infer()` requires callback signature.

So the async implementation was incomplete or mismatched with the client version.

That’s why it crashed.

---

# 16) Why the batch/async version was slower anyway

You observed:

> previous one was ~28, this is around 8

This is a known phenomenon:

### Async inference in Python can be slower than sync

because Python async adds:

* callback overhead
* thread scheduling overhead
* futures management overhead
* queue contention

If the pipeline is CPU bound, async doesn’t help.
It just adds overhead.

### Batching doesn’t help if pipeline can’t fill the batch fast enough

If frame decode/preprocess is slow, batching doesn’t saturate Triton.

### Postprocess cost scales with batch too

If you NMS per frame in Python, batching multiplies CPU load.

---

# 17) Final working state (what we achieved)

At the end:

- Triton started successfully
- TensorRT backend loaded
- Model is READY
- gRPC and HTTP servers running
- Inference works using HTTP infer endpoint
- Video demo runs end-to-end
- You generated annotated output video successfully (when enabled)

You now have a working system.

---

# 18) What the final “correct” stable deployment requirements are

## 18.1 Version alignment requirements (critical)

A TensorRT plan must match:

* TensorRT runtime major.minor.patch
* CUDA runtime (usually)
* GPU compute capability

**Never assume** you can move `.plan` between environments.

### Best practice:
Build `.plan` inside the same container / system you deploy in.

---

## 18.2 Triton backend resolution requirements

When running Triton from a rootfs / extracted folder:

You MUST ensure:

* `--backend-directory` points to correct folder
* `LD_LIBRARY_PATH` includes Triton core libs AND backend deps

Example safe env:

```bash
export LD_LIBRARY_PATH=$TRITON_ROOT/opt/tritonserver/lib:\
$TRITON_ROOT/opt/tritonserver/backends/tensorrt:\
$TRITON_ROOT/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
```

---

## 18.3 Model config requirements

Your `config.pbtxt` must match engine IO exactly:

* input dtype FP32
* output dtype FP32 (in your case)
* correct dims (5 x 8400)

Auto-complete can conflict with manual config, so:

### if config is correct, use:

```bash
--disable-auto-complete-config
```

---

## 18.4 Port conflict best practice (Runpod)

Never assume default Triton ports are free:

* HTTP: 8000
* gRPC: 8001
* metrics: 8002

We found nginx on 8001.

So best practice:

✅ run Triton on non-default gRPC port, e.g.:

```bash
--grpc-port=9001
```

---

# 19) Why “HTTP JSON infer” is slow and should be avoided

Your current script uses:

```python
"data": x.flatten().tolist()
```

This is basically worst case.

For real performance:

✅ Use Triton gRPC client with binary tensor transfer
✅ Or use HTTP with binary data format (not JSON float arrays)

---

# 20) The real FPS bottleneck breakdown (what matters most)

Your FPS has 3 main components:

### (A) Video decode FPS

OpenCV decode speed depends on:

* CPU
* codec
* file resolution
* ffmpeg backend

### (B) Preprocess + postprocess time (CPU)

* resizing
* transpose
* NMS
* drawing

### (C) Triton inference time (GPU)

This is likely extremely fast on 5090.

Your system showed GPU ~1%, so inference time is not the limit.

---

# 21) High-impact FPS optimization tactics

Here is the “big impact order”:

## #1 Switch HTTP JSON → gRPC binary

This alone can give you 10x speedup.

## #2 Batch frames

Batch size 8 or 16 typically best.

## #3 Reduce postprocess cost (NMS)

Python NMS loops kill speed.
Either:

* topK filter before NMS
* use EfficientNMS in TensorRT
* move postprocess to GPU

## #4 Disable drawing while benchmarking

Drawing reduces FPS drastically.

## #5 Avoid MP4 encoding in loop

Write raw frames or use faster codecs.

---

# 23) Final working commands (clean form)

## Build engine (TRT 10.8)

```bash
trtexec \
  --onnx=/workspace/yolo_people_triton/3_export/onnx/yolo_people_dynamic.onnx \
  --saveEngine=/workspace/yolo_people_triton/4_triton/model_repo/yolo_people/1/model.plan \
  --fp16 \
  --minShapes=images:1x3x640x640 \
  --optShapes=images:4x3x640x640 \
  --maxShapes=images:16x3x640x640 \
  --memPoolSize=workspace:4096M \
  --builderOptimizationLevel=5
```

## Run Triton

```bash
export TRITON_ROOT=/workspace/yolo_people_triton/4_triton/triton_bin/triton_rootfs
export TRITON_BIN=$TRITON_ROOT/opt/tritonserver/bin/tritonserver
export LD_LIBRARY_PATH=$TRITON_ROOT/opt/tritonserver/lib:$TRITON_ROOT/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

$TRITON_BIN \
  --model-repository=/workspace/yolo_people_triton/4_triton/model_repo \
  --backend-directory=$TRITON_ROOT/opt/tritonserver/backends \
  --disable-auto-complete-config \
  --http-port=8000 \
  --grpc-port=9001 \
  --metrics-port=8002 \
  --log-verbose=1
```

## Check readiness

```bash
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/v2/health/live
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/v2/health/ready
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/v2/models/yolo_people/ready
```

---

# 24) “Lessons learned” (Hard rules for future)

 **Rule 1:** TensorRT `.plan` is not portable. Always rebuild in deploy environment.
 **Rule 2:** Triton rootfs requires explicit backend directory and libs.
 **Rule 3:** Triton config must match engine IO dtype exactly.
 **Rule 4:** Runpod containers might already reserve Triton ports.
 **Rule 5:** HTTP JSON inference is for debugging only, not performance.
 **Rule 6:** If GPU util is low, pipeline is CPU bound, not inference bound.
 **Rule 7:** Async inference in Python is not always faster than sync batching.