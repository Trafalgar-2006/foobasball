# Speeding up a multi-detector YOLO football pipeline on a free Colab T4, and improving jersey-number recognition beyond off-the-shelf PARSeq (open source, 2024-2026)

Context: the current football pipeline runs three detectors on every 1080p frame: the Roboflow YOLOv8x player model @1280, the YOLOv8x ball model @1280 and COCO YOLO11s persons @1280. It adds BoT-SORT GMC and per-track OCR and runs at ~2.2 fps on a 4 GB RTX 3050 laptop GPU (PyTorch FP16 via Ultralytics). Basketball runs YOLO11s @960 at ~13.6 fps. Jersey numbers come from a YOLO11n number locator (mAP50 0.979) feeding an off-the-shelf PARSeq ONNX (OnnxTR/docTR weights) on CPU onnxruntime, with a per-track vote (>=3 agreeing reads, two-digit bias). Research date: 2026-11-13.

## Q1. TensorRT on a T4: FP16/INT8 speedups for YOLOv8x/YOLO11, accuracy loss, build time, Colab pitfalls, dynamic batch

### Takeaway
On a T4, TensorRT FP16 is the safe, large win. Ultralytics publishes T4 TensorRT10 latencies at 640: YOLOv8x 14.37 ms, YOLO11m 4.7 ms, YOLO11s 2.5 ms. Across 19 newer GPUs, TRT FP16 ran 1.85-2.55x faster than ONNX FP16 (medians) with no accuracy loss. INT8 is a poor trade here: at the median it is only 0.90-1.20x faster than FP16, costs 3.4-7.6 mAP50-95 points, and has no published T4 measurement. Build the engine on the Colab T4 itself and use static shapes. The real T4 lever is replacing the YOLOv8x models (see Q2), not INT8.

### Cited Findings
**Published T4 latencies (Ultralytics, TensorRT 10, 640 px; the precision is not stated on the page)**
- YOLOv8 family: n 1.47 ms, s 2.66 ms, m 5.86 ms, l 9.06 ms, x 14.37 ms. — [Ultralytics YOLOv8 vs YOLO11](https://docs.ultralytics.com/compare/yolov8-vs-yolo11/)
- YOLO11 family: n 1.5 ms, s 2.5 ms, m 4.7 ms, l 6.2 ms, x 11.3 ms. — [Ultralytics YOLOv8 vs YOLO11](https://docs.ultralytics.com/compare/yolov8-vs-yolo11/)
- COCO mAP50-95 for the same models:
  - YOLOv8x 53.9 (68.2M params, 257.8 GFLOPs)
  - YOLO11x 54.7
  - YOLO11m 51.5 (20.1M, 68.1 GFLOPs)
  - YOLO11s 47.0 (9.4M, 21.6 GFLOPs)
  - Source: [Ultralytics YOLOv8 vs YOLO11](https://docs.ultralytics.com/compare/yolov8-vs-yolo11/)
- YOLO26 (released January 2026, AGPL-3.0/Enterprise), T4 TensorRT10 at 640:

  | Model | mAP50-95 | T4 latency |
  |---|---|---|
  | YOLO26n | 40.9 | 1.7 ms |
  | YOLO26s | 48.6 | 2.5 ms |
  | YOLO26m | 53.1 | 4.7 ms |
  | YOLO26l | 55.0 | 6.2 ms |
  | YOLO26x | 57.5 | 11.8 ms |

  The speed figures use the NMS-free head (`nms=False`). — [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- The YOLO26 arXiv paper reports COCO mAP against T4 latency measured with TensorRT 10 in FP16. This suggests the Ultralytics T4 columns are FP16, but the docs do not say so. — [YOLO26 arXiv 2509.25164 (search snippet)](https://arxiv.org/html/2509.25164v5)

**Precision speedups and accuracy loss (no T4 in either dataset)**
- In the Ultralytics docs, yolov8n on an A100 (TensorRT 8.6.1, batch 8, 640) measured as follows (values as extracted from the page):

  | Precision | Predict latency | COCO mAP50 | COCO mAP50-95 |
  |---|---|---|---|
  | FP32 | 0.52 ms | 0.52 | 0.37 |
  | FP16 | 0.34 ms | 0.52 | 0.37 |
  | INT8 | 0.28 ms | 0.47 | 0.33 |

  FP16 lost no accuracy. INT8 lost about 4 mAP50-95 points. — [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/)
- Ultralytics benchmarked YOLO26 on 19 NVIDIA GPUs, all Ampere, Ada or Hopper. **T4 (Turing) is not among them.** The runs used batch 1 at 640.
  - TensorRT FP16 vs ONNX FP16, median (range) speedups: n 2.55x (1.79-3.28), s 2.19x, m 1.85x, l 2.03x, x 1.88x (1.67-2.11).
  - TensorRT FP16 accuracy was within 0.001 mAP50-95 of ONNX FP16.
  - The ONNX execution provider used is not specified.
  - Source: [Ultralytics blog: ONNX vs TensorRT](https://www.ultralytics.com/blog/onnx-vs-tensorrt)
- On the same 19 GPUs, TensorRT INT8 was not reliably faster than TensorRT FP16. INT8 calibration used COCO128 with NVIDIA ModelOpt.

  | Model | INT8 vs FP16 speed, median (range) | mAP50-95 loss |
  |---|---|---|
  | YOLO26n | 0.90x (0.79-1.07) | 0.040 |
  | YOLO26s | 1.04x | 0.035 |
  | YOLO26m | 1.20x | 0.049 |
  | YOLO26l | 1.08x | 0.034 |
  | YOLO26x | 1.19x (0.92-1.67) | 0.076 |

  The losses were computed from the blog's table. — [Ultralytics blog: ONNX vs TensorRT](https://www.ultralytics.com/blog/onnx-vs-tensorrt)
- A secondary summary of a YOLOv8 quantization study reports static INT8 TensorRT engines at about 1.5-3.3x faster than FP32, with a drop of about 3-7 points absolute mAP50-95. The GPU and batch size are unknown, so treat this as indicative only. — [Moonlight review of "Quantization Robustness to Input Degradations for Object Detection"](https://www.themoonlight.io/en/review/quantization-robustness-to-input-degradations-for-object-detection)

**Export arguments in the current Ultralytics docs**
- `format=engine`.
- `quantize=16` (FP16) or `quantize=8` (INT8 PTQ, which needs calibration `data`/`fraction`). This replaces the deprecated `half`/`int8` flags.
- `dynamic` (default False), `batch` (default 1), `workspace` in GiB (default None = auto), `simplify` (default True, uses onnxslim), `nms`, and `opset` (18 by default).
- Example from the docs: `model.export(format="engine", dynamic=True, batch=8, workspace=4, quantize=8, data="coco.yaml")`.
- Source: [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/)

**INT8 calibration pitfalls (same page)**
- The GPU calibrator is MINMAX_CALIBRATION.
- NVIDIA recommends at least 500 representative calibration images.
- Calibration is device-specific: calibrate on the inference GPU.
- A workspace larger than device memory fails with `UNSUPPORTED_STATE`.
- INT8 shifts confidence values, so pick the operating threshold from the INT8 model's own F1 curve.
- On TensorRT 11+, INT8 uses ModelOpt explicit Q/DQ quantization and FP16 uses ModelOpt AutoCast.
- Source: [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/)

**Dynamic batch and shape rules (same page)**
- With `dynamic=True`, a smaller batch is accepted at inference, but a batch larger than the export `batch` is rejected.
- On GPUs with compute capability <=7.5 (the docs name the T4), the minimum dynamic input is 64 px (128 px for P6 models), capped at the export imgsz. This applies to TensorRT 11 INT8 exports.
- The first few inference calls are slow.
- Running at an imgsz different from the export imgsz can slow inference.
- Source: [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/)

**Engine portability (same page)**
- An `.engine` is "not a portable format". It is tuned on the build GPU, so build it on the deployment GPU and match the TensorRT/CUDA runtime.
- The page gives **no build-time figures** and **no Colab-specific notes**.
- Source: [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/)

**Build time (indirect evidence only)**
- The RF-DETR TensorRT guide says compilation is the slow step, taking tens of seconds to a few minutes. It is not a YOLO or T4 measurement. — [RF-DETR TensorRT cookbook (search snippet)](https://rfdetr.roboflow.com/latest/cookbooks/export-tensorrt/)

**Colab and export pitfalls reported by users (search snippets, not verified first-hand)**
- A Colab T4 user hit `Failed to build onnx` during TensorRT setup. A maintainer replied that TensorRT should install automatically on export. — [Ultralytics community thread](https://community.ultralytics.com/t/speed-up-inference-time-for-the-model-trained-with-yolo12x/1384)
- When onnxslim fails, the suggested workaround is `simplify=False`. — [Ultralytics community thread](https://community.ultralytics.com/t/slimming-with-onnxslim-0-1-50-fails-with-yolo-export-on-jetson-6-2-l4t/1003)
- An engine built with Ultralytics failed to deserialize ("magic tag") when moved to another pipeline. — [NVIDIA forum thread](https://forums.developer.nvidia.com/t/tensorrt-engine-fails-to-deserialize-despite-being-built-with-the-same-version-on-the-same-machine/331913)

**ONNX Runtime TensorRT and CUDA execution providers**
- NVIDIA's Triton guide says TensorRT "will provide better optimizations than the CUDA execution provider however, this depends on the exact structure of the model". — [NVIDIA Triton conceptual guide (search snippet)](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tutorials/Conceptual_Guide/Part_4-inference_acceleration/README.html)
- A Jetson Xavier user reported ONNX Runtime with the TensorRT EP running 30%+ slower than native TensorRT with pre-built engines. This is not a T4 result. — [NVIDIA forum (search snippet)](https://forums.developer.nvidia.com/t/performance-decrease-with-tensorrt-under-onnxruntime-pt2/212021)
- I found no published YOLO benchmark comparing the TRT EP with the CUDA EP on a T4.

**Colab free tier**
- Third-party sources report 2 vCPUs, about 12-13 GB system RAM, a 16 GB T4, and session limits of about 90 minutes idle and about 12 hours maximum.
- These are not from official Google documentation, and the Paperspace comparison dates from 2022.
- Sources: [Paperspace comparison](https://blog.paperspace.com/alternative-to-google-colab-pro/); [Hivenet guide](https://compute.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations)

### Inferences
- **Scaling to 1280 px:** compute grows roughly 4x from 640 to 1280, since FLOPs scale with pixel count. Estimated T4 TensorRT latency per 1280 frame:
  - Each YOLOv8x: about 57 ms.
  - YOLO11s: about 10 ms.
  - The current three-model stack therefore needs about 125 ms of GPU time per frame. That caps it near 8 fps on a T4 even with TensorRT, before NMS, tracking and OCR.
  - A single YOLO11m or YOLO26m at 1280 is about 19 ms (a ceiling near 50 fps). YOLO11s or YOLO26s at 1280 is about 10 ms.
  - These are linear extrapolations, not measurements. Small models often scale sub-linearly because they underuse the GPU at 640.
- **FP16 or INT8:** use FP16 (`quantize=16`, or `half=True` on older releases). INT8 gains are no more than about 1.2x at the median on newer GPUs. Turing is not covered by any INT8 measurement found. The 3.4-7.6 point mAP loss is risky for the small-object ball class, the weakest class (see Q2). If INT8 is tried, calibrate on 500+ in-domain football frames on the T4 itself, then re-validate ball AP and thresholds.
- **Shapes and batch:** prefer a static `imgsz=1280` engine with a fixed `batch`. This avoids the dynamic-profile and imgsz-mismatch slowdowns the docs warn about. For offline video, batches of 2-8 consecutive frames are possible, but no T4 batch-scaling data was found (see Gaps).
- **Colab sessions:** engines are tied to the GPU and TensorRT version, and Colab images change over time. Cache the `.engine` file on Drive keyed by GPU and TensorRT version, and rebuild it once per new runtime. Do not ship engines between machines.
- **Colab CPU:** with 2 vCPUs, CPU-side work (decode, GMC optical flow, CPU OCR, plotting and encoding) is likely to dominate once detection drops to about 10-20 ms (see Q3).

### Gaps
- No published T4-specific INT8 vs FP16 measurement was found for YOLOv8x, YOLO11 or YOLO26. The Ultralytics 19-GPU study excludes Turing, and its per-GPU table (ultralytics.com/benchmarks) was not retrievable as text.
- No published TensorRT build time for YOLOv8x or YOLO11 at 1280 on a T4.
- No T4 numbers at imgsz 1280, and no PyTorch FP16 vs TensorRT FP16 comparison on a T4.
- No published TensorRT EP vs CUDA EP YOLO benchmark on a T4.
- No T4 batch-size throughput curve for YOLO with TensorRT.

## Q2. Replacing the three detectors with one: a single YOLO11 s/m @1280 for player/goalkeeper/referee/ball, data licences, distillation

### Takeaway
Roboflow's own football "player" model already detects players, goalkeepers, referees and the ball, so one 4-class model is the intended design. Its YOLOv8x @1280 baseline is weak only on the ball (mAP50 0.507, recall 0.404). A YOLO11m or YOLO26m @1280 is about 3x cheaper than YOLOv8x on a T4; on COCO it gives up about 2.4 mAP points (YOLO11m) or about 0.8 (YOLO26m). Ultralytics added same-family feature distillation in v8.4.77 (`distill_model`), so YOLOv8x cannot teach a YOLO11 student directly. Licences:
- The Roboflow dataset forks list CC BY 4.0, which is AGPL-compatible with attribution.
- SoccerNet videos are NDA-gated.
- SN-GSR-2025 on Hugging Face is tagged GPL-3.0.

### Cited Findings
**Roboflow sports repo and baseline model**
- The roboflow/sports soccer example uses "YOLOv8 (Player Detection) - Detects players, goalkeepers, referees, and the ball". There is a separate ball dataset and model, plus a pitch keypoint model. The repo licence is MIT. — [roboflow/sports soccer example](https://github.com/roboflow/sports/tree/main/examples/soccer); [roboflow/sports](https://github.com/roboflow/sports)
- Roboflow's player-detector training command is `yolo task=detect mode=train model=yolov8x.pt data=... batch=6 epochs=50 imgsz=1280 plots=True`. The dataset is `roboflow-jvuqo/football-players-detection-3zvbc` version 10. Training took "50 epochs completed in 0.677 hours" on an NVIDIA L4. — [train_player_detector.ipynb](https://raw.githubusercontent.com/roboflow/sports/main/examples/soccer/notebooks/train_player_detector.ipynb)
- Validation results from the same notebook (43 images, 1,025 instances):

  | Class | P | R | mAP50 | mAP50-95 |
  |---|---|---|---|---|
  | all | 0.934 | 0.719 | 0.786 | 0.596 |
  | ball | 0.94 | 0.404 | 0.507 | 0.27 |
  | goalkeeper | 0.906 | 0.75 | 0.829 | 0.681 |
  | player | 0.952 | 0.899 | 0.928 | 0.791 |
  | referee | 0.936 | 0.822 | 0.878 | 0.64 |

  Source: [train_player_detector.ipynb](https://raw.githubusercontent.com/roboflow/sports/main/examples/soccer/notebooks/train_player_detector.ipynb)
- Linked datasets: [football-players-detection-3zvbc](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc), [football-ball-detection-rejhg](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg), and [basketball-jersey-numbers-ocr](https://universe.roboflow.com/roboflow-jvuqo/basketball-jersey-numbers-ocr). Source: [roboflow/sports](https://github.com/roboflow/sports)

**Licences of the football datasets**
- The original Universe page returned HTTP 403, so its licence could not be read directly.
- Public forks of the same dataset list "CC BY 4.0" with ball/goalkeeper/player/referee classes. — [kick-data fork](https://universe.roboflow.com/kick-data/football-players-detection-3zvbc-7ocfe-jzrw7); [Inovako fork](https://universe.roboflow.com/inovako-kcirb/football-players-detection-jwuwe)
- SoccerNet: "Some datasets containing protected video content are gated and require a Hugging Face account and acceptance of the SoccerNet Non-Disclosure Agreement (NDA)." The page has no commercial-use terms. The tracking data is described as "Tracklets for the players, the referees and the ball on the main camera clips". — [SoccerNet data page](https://www.soccer-net.org/data)
- The SoccerNet-v2 DevKit requires signing an NDA for the LQ/HQ videos. — [SoccerNetv2-DevKit (search snippet)](https://github.com/SilvioGiancola/SoccerNetv2-DevKit)
- Datasets derived from SoccerNet video restate the restriction as "research/education purposes only (non-commercial)" for the video content. — [SoccerChat on HF (search snippet)](https://huggingface.co/datasets/SimulaMet/SoccerChat)
- SoccerNet/SN-GSR-2025 on Hugging Face is tagged **gpl-3.0**, with no gate shown. It has 123,167 rows (35.1 GB): train 42.8k, validation 43.6k, test 36.8k. The page does not list classes, roles or jersey annotations. — [SN-GSR-2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025)

**Knowledge distillation in Ultralytics**
- Ultralytics released built-in distillation in v8.4.77. — [newreleases: ultralytics 8.4.77](https://newreleases.io/project/pypi/ultralytics/release/8.4.77)
- How it works:
  - Usage is `model.train(..., distill_model="teacher.pt", dis=6.0)`.
  - The teacher is frozen. Features come from the three neck layers that feed the Detect head.
  - A projector of two 1x1 convolutions with ReLU maps student features to the teacher's channels, scored with a score-weighted L2 loss.
  - The exported model contains only the student, so inference cost is unchanged.
  - Source: [Ultralytics knowledge distillation guide](https://docs.ultralytics.com/guides/knowledge-distillation)
- Constraints:
  - Teacher and student must be the same YOLO family: "Cross-family distillation ... is not supported".
  - Both must use the same task and dataset, and the same `nc`/`names`.
  - Only the detect task has verified accuracy gains.
  - Training time and memory rise because of the teacher's forward pass. No overhead figures are given.
  - Source: [Ultralytics knowledge distillation guide](https://docs.ultralytics.com/guides/knowledge-distillation)
- Reported COCO gains (mAP50-95, 640, NMS head):

  | Student | Teacher | Baseline → distilled |
  |---|---|---|
  | YOLO26n | yolo26s | 40.9 → 41.5 |
  | YOLO26s | yolo26m | 48.6 → 49.2 |
  | YOLO26m | yolo26x | 53.1 → 53.9 |
  | YOLO26l | yolo26x | 55.0 → 56.0 |

  Source: [Ultralytics knowledge distillation guide](https://docs.ultralytics.com/guides/knowledge-distillation)
- Before v8.4.77, users subclassed `DetectionTrainer` to add distillation themselves (YOLO11n student, YOLO11m teacher). — [Ultralytics community thread](https://community.ultralytics.com/t/implementing-knowledge-distillation-with-yolo11n-student-and-yolo11m-teacher-in-ultralytics-trainer/1743)

**Football-specific comparisons (only small-model results found)**
- A RoboCup robot-football thesis reports mAP@0.50 of 0.880 for YOLOv8-S, 0.881 for YOLO11-S and 0.932 for D-FINE-S. This is robot football, not broadcast footage. — [UvA BSc thesis (search snippet)](https://staff.fnwi.uva.nl/a.visser/education/bachelorAI/BSc_Thesis_Dário_Xavier_Catarrinho-2.pdf)
- No published head-to-head of YOLO11s/m against YOLOv8x on broadcast football at 1280 was found.

**YOLO26 small-object changes**
- STAL (Small-Target-Aware Label Assignment) improves positive-label coverage for small objects. ProgLoss shifts training emphasis toward the inference-time head. The NMS-free head is optional. — [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)

### Inferences
- **Recommended design:** train one 4-class model (player, goalkeeper, referee, ball) at imgsz 1280. Candidates are YOLO11m or YOLO26m for accuracy, and YOLO11s or YOLO26s for speed.
  - Training data: merge football-players-detection with football-ball-detection, remapping the ball dataset's labels into the 4-class scheme.
  - This replaces both YOLOv8x models. The COCO-person model can likely be dropped once the merged model's player recall is checked on the user's clips; it seems to exist to catch players the Roboflow model misses.
  - GPU-cost estimate on a T4 at 1280: about 19 ms (m) or 10 ms (s), against about 125 ms for the current stack (Q1 extrapolation).
- **Expected accuracy:** the COCO deltas against YOLOv8x are YOLO11m -2.4, YOLO26m -0.8 and YOLO11s -6.9 mAP points. On a narrow 4-class domain dataset the gap is usually smaller (unverified for football).
  - The decisive metric is ball AP/recall at 1280, where the YOLOv8x baseline already scores only 0.507 mAP50.
  - The validation split is only 43 images, so per-class numbers are noisy. Validate on held-out frames from the user's own clips.
- **Distilling from YOLOv8x:** Ultralytics distillation requires the same family, so YOLOv8x cannot teach YOLO11 or YOLO26 directly. Two practical routes:
  - (a) Offline pseudo-label distillation. Run the current 3-model ensemble (YOLOv8x players, YOLOv8x ball, plus COCO persons mapped to player) on unlabeled match frames. Review or filter the labels, add them to training, and train the s/m student. This has no family constraint.
  - (b) Built-in distillation. Train a YOLO26x or YOLO11x teacher on the merged 4-class data, then distill into a YOLO26m/s or YOLO11m/s student. Expect roughly +0.6 to +1.0 mAP based on the COCO table.
- **Training cost:** Roboflow's YOLOv8x @1280 run took 0.677 h for 50 epochs on an L4 (batch 6). The T4 is slower than the L4 (not quantified here). An m or s model should still fit a free-Colab session at 1280, but this is unmeasured. Use small batches (4-8) at 1280 to fit 15-16 GB.
- **Licences:**
  - Ultralytics (AGPL-3.0), Roboflow CC BY 4.0 data (attribution) and SN-GSR-2025 (GPL-3.0) are combinable with an AGPL-3.0 project.
  - SoccerNet video frames are NDA-gated and research-only. Weights trained on them should be treated as research-only unless SoccerNet's NDA says otherwise. The NDA text itself was not available.
  - RF-DETR (Apache-2.0) is a non-YOLO alternative. Roboflow chose RF-DETR-S for basketball, but it would sit outside the Ultralytics distillation and TensorRT tooling.

### Gaps
- The original football-players-detection-3zvbc licence was not verified first-hand (403). The fork listings imply CC BY 4.0. The football-ball-detection-rejhg licence was not checked.
- SN-GSR-2025's class list (whether it includes the ball), its jersey/team annotations, and whether its images are NDA-derived were not visible on the HF page. The GPL-3.0 tag may cover only the annotations.
- The SoccerNet NDA's exact clauses (commercial use, model weights) were not retrievable.
- No published football benchmark of YOLO11s/m or YOLO26s/m against YOLOv8x at 1280, and no published T4 training time at 1280.

## Q3. Other throughput levers: GPU video decode, batching, onnxruntime-gpu for PARSeq, async I/O, frame skipping with interpolation

### Takeaway
Decode is not the bottleneck at 2-10 fps. A T4 has 2 NVDEC engines, and NVIDIA's own 1080p decode numbers (measured on an L40G, 1 thread) are about 880 fps. Once detection is a single TensorRT model, the next costs on a 2-vCPU Colab VM are CPU-side:
- BoT-SORT sparse-optical-flow GMC.
- PARSeq on CPU.
- Drawing and encoding.

Move OCR to the GPU in batches, read numbers every few frames per track, keep or turn off GMC depending on camera motion, and pipeline decode, inference and encode in threads. Detecting every N frames with tracker prediction in between (Norfair's `period`) roughly divides detector cost by N, but is risky for the ball.

### Cited Findings
**GPU video decode**
- NVDEC engine counts per GPU: **T4: 2**, L40G: 3, A100: 5, RTX 4090: 2, RTX 3090: 1. — [PyNvVideoCodec performance note](https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-prog-guide/application-note.html)
- PyNvVideoCodec decode on an L40G (3 NVDECs), 1080p30 clips:
  - Sequential decode: 886 fps with 1 thread, 2,615 fps with 3 threads.
  - Cached-decoder 1080p H.264: about 2,390-2,602 fps.
  - Transcoding: 1,072 fps vs 389 fps for FFmpeg run per segment.
  - **No T4 numbers are published.**
  - Source: [PyNvVideoCodec performance note](https://docs.nvidia.com/video-technologies/pynvvideocodec/pynvc-api-prog-guide/application-note.html)
- PyNvVideoCodec licence: the PyPI and NVIDIA developer pages say MIT. The 2.1 docs, however, include an NVIDIA DesignWorks SDK licence with restrictions. This is a conflict to resolve before bundling it with an AGPL project. — [PyPI](https://pypi.org/project/PyNvVideoCodec); [PyNvVideoCodec licence page (search snippet)](https://docs.nvidia.com/video-technologies/pynvvideocodec/license/index.html); [NVIDIA developer page](https://developer.nvidia.com/pynvvideocodec)
- TorchCodec:
  - Licence: BSD-3.
  - Usage: `VideoDecoder(path, device="cuda")` decodes on the GPU. It needs NVDEC/NVENC hardware for the formats used and an FFmpeg 4-9 build with shared libraries.
  - `pip install torchcodec` gives CUDA-enabled wheels on Linux x86.
  - The latest listed version is 0.17, which needs torch >= 2.11 and Python >= 3.11.
  - Source: [meta-pytorch/torchcodec](https://github.com/meta-pytorch/torchcodec)
- TorchCodec's CUDA docs say GPU decoding helps mainly for "large-resolution videos" and large batches that saturate the CPU. They advise experimenting, and note that GPU-decoded frames are only approximately equal to CPU-decoded frames, not bit-exact. — [TorchCodec CUDA example (search snippet)](https://docs.pytorch.org/torchcodec/0.4/generated_examples/basic_cuda_example.html); [PyTorch blog (search snippet)](https://pytorch.org/blog/torchcodec/)

**Tracker cost (BoT-SORT GMC)**
- Ultralytics BoT-SORT uses `gmc_method: sparseOptFlow` by default. Other options are `orb`, `sift`, `ecc` and `none`.
- `none` saves "a few ms/frame" for a static camera. `ecc` is "more accurate but slower".
- ReID is off by default "to minimize overhead". With `model: auto` it reuses detector features.
- Source: [Ultralytics tracking docs](https://docs.ultralytics.com/modes/track/)

**OCR on the GPU**
- OnnxTR is Apache-2.0. Install `pip install "onnxtr[gpu]"`; it requires CUDA and cuDNN. Providers are set through `EngineConfig`, for example `CUDAExecutionProvider`. — [OnnxTR](https://github.com/felixdittrich92/OnnxTR)
- OnnxTR's own benchmark covers the full document-OCR pipeline, so it is only indicative for crop-level OCR:

  | Hardware | FUNSD | CORD |
  |---|---|---|
  | GPU (RTX 4080) | ~0.06 s/page (FP16 ~0.05) | ~0.04 s/page |
  | CPU (i7-14700K) | ~0.57 s/page | ~0.25 s/page |

  Source: [OnnxTR](https://github.com/felixdittrich92/OnnxTR)
- OnnxTR's 8-bit models are a CPU speed option that "can in general lead to poorer accuracy". Custom or fine-tuned PARSeq ONNX models load with `parseq("path.onnx", vocab=...)`. — [OnnxTR](https://github.com/felixdittrich92/OnnxTR)
- Reference PARSeq has 23.833M params and 3.255 GFLOPs. Its benchmark (NAR decoding, 3 refinement iterations, 1 thread, hardware not named) reports a median of 14.87 ms. ONNX export is covered in the repo's issue #12. — [baudm/parseq](https://github.com/baudm/parseq)

**Frame skipping and OCR sampling**
- Norfair supports running the detector every N frames: call `update()` every frame and pass `period=N` when detections arrive. `detections=None` marks a skipped frame. Its OpenPose demo skips 1 in 2 frames and is "up to 2 times faster". A pull request (#304) adjusts hit-counter handling during skips; whether it has been merged was not confirmed. — [Norfair issue #241 (search snippet)](https://github.com/tryolabs/norfair/issues/241); [Norfair PR #304](https://www.github.com/tryolabs/norfair/pull/304)
- Confidence-Triggered Detection skips detection on frames judged to be "intermediate states" using tracker confidence. It claims to preserve accuracy, but the abstract gives no numbers. — [arXiv 1902.00615](https://arxiv.org/abs/1902.00615)
- Roboflow's basketball pipeline reads numbers only every 5 frames and confirms a number after 3 consecutive identical reads. The full pipeline (including SAM2) runs at about 1-2 FPS on a T4, with SAM2 as the bottleneck. — [Roboflow: identify basketball players](https://roboflow.com/blog/identify-basketball-players)

**Batching**
- Ultralytics dynamic engines reject batches above the export `batch`. The docs' INT8 example uses `batch=8`. — [Ultralytics TensorRT integration](https://docs.ultralytics.com/integrations/tensorrt/)

### Inferences
Priority order for the football pipeline on a Colab T4, by estimated gain:
1. One 4-class TensorRT FP16 detector @1280 (Q1/Q2). This turns about 125 ms of GPU time into about 10-20 ms.
2. **Move PARSeq to the GPU.** Use onnxruntime-gpu (the CUDA EP via OnnxTR's `[gpu]` extra), and stack all number crops for a frame into one batch.
   - Run OCR only every 3-5 frames per track, and only when the YOLO11n number locator fires. Roboflow samples every 5 frames.
   - On 2 vCPUs, CPU PARSeq at about 15 ms per crop (single thread) times many players per frame can rival detector time.
   - The TRT EP may be faster still. But PARSeq's iterative refinement and decoding loops are an unverified fit for TensorRT, so start with the CUDA EP.
3. **GMC:** keep `sparseOptFlow` for broadcast pans and zooms. Run it on a downscaled frame (the Ultralytics GMC class has a downscale factor; its default value was not verified here). Use `none` only for static-camera clips. GMC is CPU work, so it competes for the 2 vCPUs.
4. **Threads and queues:** run decode, inference, and tracking/OCR/annotation/encode as separate stages. With only 2 vCPUs, GPU decode (torchcodec `device="cuda"` or PyNvVideoCodec) frees CPU for GMC and annotation. It also avoids a host-to-device copy of the 1080p frame. GPU encode (NVENC via FFmpeg `h264_nvenc`) frees CPU for the writer, but this specific option was not researched.
5. **Batching consecutive frames** (batch 2-4 at 1280) raises GPU utilisation for offline processing. The gain on a T4 is unmeasured, and memory at 1280 limits the batch size.
6. **Frame skipping:** detecting every 2nd frame and relying on Kalman predictions halves detector cost. The ball moves fast and is small, so skipping hurts ball tracking most. A hybrid is to run the full detector every 2nd frame and a cheap ball-only crop search in between, but this is unvalidated.
7. **Decord:** no current maintenance information was found. Torchcodec is the actively maintained PyTorch option.

### Gaps
- No T4 NVDEC decode fps for 1080p H.264/H.265 was found, and no torchcodec CUDA vs CPU decode benchmark on a Colab T4.
- No T4 batch-size vs throughput curve for YOLO with TensorRT.
- No published PARSeq latency on a T4 for onnxruntime-gpu or TensorRT, and no check of whether docTR/OnnxTR PARSeq converts cleanly to TensorRT.
- Decord's maintenance status was not checked. Ultralytics `vid_stride` (predict-mode frame stride) and GMC downscale defaults were not re-verified in this session.
- No quantitative published accuracy/speed trade-off for detect-every-N-frames in football tracking was retrieved; the CTD paper's numbers were not accessible.

## Q4. Jersey numbers: fine-tuning PARSeq or a digit classifier on SoccerNet Jersey, licences, published gains, T4 cost, legibility, pose crops, Roboflow basketball results

### Takeaway
The "+7 points" is confirmed. In Koshkina & Elder's pipeline (CVPRW 2024), swapping off-the-shelf PARSeq for PARSeq fine-tuned on (weakly labelled) SoccerNet crops lifts SoccerNet test tracklet accuracy from 80.51% to 87.45% (+6.94); hockey-only fine-tuning gives 83.90%. Main-subject (ReID outlier) filtering is worth about 2.9 points, and the two-digit bias about 0.7. Two caveats apply:
- The 2023 challenge top entries reached 90.95-92.85% with STR ensembles or CLIP fine-tuning.
- Koshkina's code and weights are **CC BY-NC 3.0 (non-commercial)**, and the SoccerNet jersey data carries no stated licence. An AGPL project should re-implement the ideas on Apache-2.0 PARSeq with its own or GPL/CC-BY data.

On basketball, Roboflow's fine-tuned digit classifier (ResNet, 93%) beat fine-tuned SmolVLM2 (86%; 56% base).

### Cited Findings
**Koshkina & Elder 2024 pipeline**
- Legibility classifier: ResNet34, ImageNet-pretrained, fine-tuned on hockey legibility data with a balanced subset. Settings: 20 epochs, lr 0.001, momentum 0.9, SGD with Sharpness-Aware Minimization. Hockey test results: 94.5% accuracy, 71.7% F1. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- Pose crop: ViTPose (COCO). The torso box spans the shoulder and hip joints, padded 5 px left, right and bottom. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- STR: PARSeq fine-tuned for 25 epochs with label length limited to 2, otherwise default settings. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- Main-subject filtering: Centroid-ReID features with Gaussian outlier removal (K=3, N=3.5). — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- Soccer labels: the soccer legibility and STR training data are pseudo-labels produced by the hockey-trained models. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- Aggregation: the best method is a heuristic confidence-weighted majority vote. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)

**Koshkina & Elder 2024 results**
- SoccerNet: 87.45% test, 79.31% challenge. Hockey image-level: 91.4%, vs 85.4% for PARSeq out of the box. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- Cross-sport STR table:

  | PARSeq training | Test hockey | Test soccer |
  |---|---|---|
  | Original (no fine-tuning) | 85.40% | 80.51% |
  | Fine-tuned on hockey | 91.40% | 83.90% |
  | Fine-tuned on soccer | 65.84% | 87.45% |

  Fine-tuning on soccer alone collapses hockey accuracy, so the fine-tuned model is domain-specific. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- SoccerNet test ablations (full heuristic pipeline = 87.45%):

  | Variant | Accuracy |
  |---|---|
  | No two-digit bias | 86.79% |
  | No bias and no threshold | 85.38% |
  | No main-subject filtering | 84.56% |
  | Probabilistic aggregation | 85.22% |

  There is no isolated ablation for the legibility classifier or the pose crop, and no compute or training-time figures. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)
- Hockey data: 3,531 jersey-labelled training crops, 233 validation, 486 test. Legibility training: 4,706 legible out of 94,036 images. — [arXiv 2405.13896](https://arxiv.org/html/2405.13896)

**Koshkina repo and licence**
- Licence: "This work is licensed under a Creative Commons Attribution-NonCommercial 3.0 Unported License." This is **non-commercial and incompatible with AGPL redistribution of the code or weights.** — [mkoshkina/jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline)
- The repo ships PARSeq weights (original, hockey and SoccerNet fine-tuned) and legibility weights. Hockey data is available on request only. The stack is pytorch 1.9.0 with a separate conda environment per dependency (SAM, Centroid-ReID, ViTPose, PARSeq). — [mkoshkina/jersey-number-pipeline](https://github.com/mkoshkina/jersey-number-pipeline)

**SoccerNet Jersey dataset (SN-Jersey 2023)**
- 2,853 tracklets in total. The challenge set has 1,211 tracklets with hidden labels. Classes are 1-99 plus -1 (not visible). The random baseline is 3.93%. — [SoccerNet/sn-jersey](https://github.com/SoccerNet/sn-jersey); [arXiv 2309.06006](https://arxiv.org/html/2309.06006)
- Download with the SoccerNet pip package: `downloadDataTask(task="jersey-2023", split=["train","test","challenge"])`. No password or NDA is mentioned. — [SoccerNet/sn-jersey](https://github.com/SoccerNet/sn-jersey)
- **No licence or terms text** appears on GitHub. The only text is a citation request. — [SoccerNet/sn-jersey](https://github.com/SoccerNet/sn-jersey)
- The HF copy is 3.57 GB with "No dataset card yet" and no licence tag. — [HF SoccerNet/SN-Jersey-2023](https://huggingface.co/datasets/SoccerNet/SN-Jersey-2023)

**SoccerNet 2023 challenge (15 teams)**
- ZZPM, 92.85%: DBNet++ text-detection filter (confidence >=0.9), heavy augmentation including multi-frame overlay, and an ensemble of SVTR-tiny/small, SATRN, NRTR and ASTER with voting. — [arXiv 2309.06006](https://arxiv.org/html/2309.06006)
- UniBw Munich-VIS, 90.95% challenge (90.09% test): zero-shot CLIP ViT-L/14 pseudo-labels on the SoccerNet Re-ID dataset, then two fine-tuned CLIP image encoders. Per-tracklet majority vote over images with >70% probability. The team did not use the challenge labels because of their "high amount of label noise". — [arXiv 2309.06006](https://arxiv.org/html/2309.06006)
- zzzzz, 88.08%: DeepSOLO text detection plus a sequence model over the tracklet. — [arXiv 2309.06006](https://arxiv.org/html/2309.06006)
- MT-IOT, 81.70%: multi-task video classifier with separate digit heads. — [arXiv 2309.06006](https://arxiv.org/html/2309.06006)
- AIBrain, 75.18%: ESRGAN upscaling plus pose keypoints to localize the number. — [arXiv 2309.06006](https://arxiv.org/html/2309.06006)

**Later work**
- Grad (CVPR 2025 workshop), single-stage and uncertainty-aware, with no explicit number detection (digit-compositional heads plus a Dirichlet uncertainty head):
  - ViT-B trained on SoccerNet: 86.37% test, 83.52% challenge.
  - ViT-B trained on a "200M" dataset: 85.62% challenge.
  - The same model fine-tuned on SoccerNet: 88.27% test.
  - The Dirichlet head adds +3.09 points.
  - Code is at github.com/lukaszgrad/uncertainty-jnr. **The code licence is not stated.**
  - Source: [Grad JNR project page](https://lukaszgrad.github.io/jnr)
- The SoccerNet 2025 challenge report describes a jersey-number component built from Gaussian outlier rejection, ViTPose torso crops and PARSeq. Koshkina-style pipelines remain the common baseline. — [arXiv 2508.19182 (search snippet)](https://arxiv.org/pdf/2508.19182)

**Roboflow basketball results (Sep 30, 2025)**
- Data: 3.6k jersey-number crops from the 2025 NBA Playoffs. The classes are imbalanced and incomplete: "8" appears 315 times (8.7%) and "6" only 8 times (0.2%).
- Results on the test set:

  | Model | Accuracy |
  |---|---|
  | SmolVLM2, base | 56% |
  | SmolVLM2, fine-tuned | 86% |
  | ResNet classifier, fine-tuned | 93% |

- The text calls the classifier "ResNet-32", but the linked model page says resnet-18.
- Number crops come from an RF-DETR "number" class. They are associated with players by IoS >= 0.9 against SAM2 masks. Reads are sampled every 5 frames, and a number is confirmed after 3 identical consecutive reads.
- RF-DETR is Apache-2.0.
- Source: [Roboflow: identify basketball players](https://roboflow.com/blog/identify-basketball-players)

**Licences and speeds of the building blocks**
- PARSeq: "Majority of the code is licensed under the Apache License v2.0". Fine-tuning settings include `charset=`, `model.max_label_length`, and `pretrained=` to load a checkpoint. Training hardware and time are not reported. — [baudm/parseq](https://github.com/baudm/parseq)
- RTMPose (MMPose): RTMPose-m reaches 75.8 COCO AP.

  | Variant | TRT-FP16 on GTX 1660 Ti | ONNX Runtime on i7-11700 CPU |
  |---|---|---|
  | RTMPose-t | 1.06 ms | 3.20 ms |
  | RTMPose-s | 1.39 ms | 4.48 ms |
  | RTMPose-m | 2.29 ms | 11.06 ms |
  | RTMPose-l | 3.46 ms | - |

  rtmlib runs RTMPose without PyTorch or MMCV. No T4 numbers are published. — [MMPose RTMPose project](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose)
- MMPose is Apache-2.0 ("This project is released under the Apache 2.0 license"). rtmlib is listed as Apache-2.0. The licence of the pretrained RTMPose weights is not confirmed. — [open-mmlab/mmpose](https://github.com/open-mmlab/mmpose); [rtmlib listing](https://awesome.ecosyste.ms/projects/github.com%2Ftau-j%2Frtmlib)
- ViTPose: the HF model card lists Apache-2.0. — [usyd-community/vitpose-base](https://huggingface.co/usyd-community/vitpose-base)
- AGPL-native pose option, YOLO26-pose on a T4 with TensorRT10 at 640:

  | Model | Latency | mAPpose50-95 |
  |---|---|---|
  | YOLO26n-pose | 1.8 ms | 57.2 |
  | YOLO26s-pose | 2.7 ms | 63.0 |
  | YOLO26m-pose | 5.0 ms | 68.8 |

  Source: [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/)

### Inferences
Concrete upgrade path for the existing YOLO11n-locator + PARSeq + vote pipeline, ranked by evidence:
1. **Fine-tune PARSeq on in-domain jersey crops.** Use a digits-only charset and `max_label_length=2`, starting from the Apache-2.0 baudm/parseq pretrained weights. This is the best-documented single gain: +3.4 points from out-of-domain (hockey) data, +6.9 from in-domain soccer data.
   - Crops: run the user's own number locator on SN-Jersey tracklets or the user's own clips.
   - Labels: SN-Jersey's labels are per tracklet. Following Koshkina, propagate each tracklet label to its legible frames, or pseudo-label with the current pipeline plus manual review.
   - Running it: export to ONNX and run through onnxruntime-gpu. OnnxTR accepts a custom ONNX PARSeq with a custom vocab. Fine-tuning baudm PARSeq means leaving the docTR weights. docTR's own training scripts are the alternative, but they were not researched here.
2. **Add main-subject filtering per track** (about +2.9 points in the ablation). Drop crops whose appearance embedding is an outlier for the track; this targets occlusion swaps. An AGPL-friendly option is Ultralytics' own ReID features or classifier embeddings (`model: auto`). Centroid-ReID is not needed.
3. **Add a legibility gate.** A small classifier (ResNet18/34 or YOLO11n-cls) on locator crops; Koshkina's ResNet34 reached 71.7% F1 on hockey. Locator confidence plus PARSeq confidence thresholds is a cheap first version. The user's existing ">=3 agreeing reads plus two-digit bias" already matches Koshkina's heuristic consolidation. The bias is worth about 0.7 points there.
4. **Pose-guided torso crops** are mainly a fallback when the number locator misses, since the locator already localizes digits. YOLO26n-pose (1.8 ms on a T4, AGPL) avoids new licences and dependencies. RTMPose and ViTPose code are Apache-2.0 (compatible), but their weight licences are unverified.
5. **Closed-set digit classifier, the Roboflow approach.** Two heads (tens and units), or 100 classes. On basketball it beat a fine-tuned VLM (93% vs 86%). It fails on numbers unseen in training, which matters given SN-Jersey's imbalance. PARSeq with a digits-only charset generalizes better to unseen numbers. An ensemble or vote of both is plausible but not validated.
6. **Training cost on a T4** (unmeasured): PARSeq is 23.8M params at 32x128 input. 25 epochs on a few thousand crops is likely minutes to well under an hour on a T4. The legibility ResNet34 (20 epochs) is similar.
7. **Licence summary for an AGPL-3.0 project:**

   | Component | Licence | Use in an AGPL project |
   |---|---|---|
   | baudm/parseq | Apache-2.0 | OK |
   | OnnxTR | Apache-2.0 | OK |
   | Ultralytics | AGPL-3.0 | OK |
   | MMPose/rtmlib, ViTPose code | Apache-2.0 | OK |
   | RF-DETR | Apache-2.0 | OK |
   | Koshkina pipeline code and weights | CC BY-NC 3.0 | **Non-commercial: do not vendor or redistribute.** Re-implement the method instead. |
   | SN-Jersey data | No licence stated; derived from NDA-gated SoccerNet broadcast video | **Treat as research-only.** Weights trained on it carry that risk. |
   | SN-GSR-2025 | GPL-3.0 tag | Possible cleaner source if it contains jersey labels (unverified) |

### Gaps
- No published training time or cost for fine-tuning PARSeq or the legibility classifier on a T4. Koshkina reports none, and the PARSeq README reports none.
- SN-Jersey licence and terms are unstated on both GitHub and HF. Whether SN-GSR-2025's GPL-3.0 tag covers images, and whether it has jersey labels, is unverified.
- No T4 inference speed for ViTPose or RTMPose; only GTX 1660 Ti and CPU numbers were found.
- Licences of the RTMPose and ViTPose pretrained weights (as distinct from the code), SmolVLM2, CLIP and Centroid-ReID were not verified.
- The code licence of Grad's uncertainty-jnr is not stated.
- Roboflow's ResNet variant is inconsistent (the text says "ResNet-32", the model page says resnet-18). Roboflow's train/test split sizes and training hardware are not given.
- No published comparison of the user's exact setup (a YOLO11n number locator in place of a pose-guided torso crop) against Koshkina's pose crops.
