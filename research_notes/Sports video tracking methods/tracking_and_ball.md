# Open-source MOT and small-ball detection for broadcast football/basketball (2024-2026)

Scope: broadcast video with panning and zooming cameras, open-source code only. Target hardware is a free Colab T4 (16 GB) and a 4 GB RTX 3050 laptop. All web sources were read on 2026-11-13. Benchmark numbers are only comparable **within one table**, because detector, split and oracle-versus-detector settings differ between tables (see the conflicts noted below).

## Q1. How do ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, StrongSORT and newer sports trackers compare (HOTA/IDF1/AssA/FPS)?

### Takeaway
On sports data, association is the bottleneck, not detection (SportsMOT DetA is high while AssA is low). Motion-plus-CMC trackers (BoT-SORT, OC-SORT family) and appearance-aware sports trackers beat plain ByteTrack. Rankings change between tables, so no single number settles it. **BoT-SORT (+ReID) is the strongest tracker that ships natively in Ultralytics** on SportsMOT and SoccerNet in Roboflow's like-for-like evaluation. Sports-specific methods (Deep-EIoU, GTA, McByte) score higher but take extra integration work.

### Cited Findings

**Original papers (MOT17/MOT20/DanceTrack)**
- ByteTrack: MOT17 test 80.3 MOTA, 77.3 IDF1, 63.1 HOTA at 30 FPS on one V100 (detector included). The key idea is to associate almost every box, including low-score ones; this lifts IDF1 by 1-10 points when added to 9 other trackers. Code: github.com/ifzhang/ByteTrack — [ByteTrack arXiv 2110.06864](https://arxiv.org/abs/2110.06864)
- BoT-SORT: MOT17 80.5 MOTA, 80.2 IDF1, 65.0 HOTA; ranked first on MOT17 and MOT20. It combines motion and appearance, camera-motion compensation and a more accurate Kalman state vector. Code: github.com/NirAharon/BOT-SORT — [BoT-SORT arXiv 2206.14651](https://arxiv.org/abs/2206.14651)
- OC-SORT: observation-centric re-update (ORU) rebuilds a virtual trajectory across occlusions to fix accumulated Kalman error. It is aimed at non-linear motion, and is strongest on DanceTrack. It runs at "700+ FPS on a single CPU" given off-the-shelf detections (association only). Code: github.com/noahcao/OC_SORT — [OC-SORT arXiv 2203.14360](https://arxiv.org/abs/2203.14360)
- Deep OC-SORT: adds adaptive appearance matching on top of OC-SORT. HOTA is 63.9 on MOT20 (1st), 64.9 on MOT17 (2nd) and 61.3 on DanceTrack (SOTA at the time). Code: github.com/GerardMaggiolino/Deep-OC-SORT — [Deep OC-SORT arXiv 2302.11813](https://arxiv.org/abs/2302.11813)
- StrongSORT / StrongSORT++: an upgraded DeepSORT plus two add-ons. AFLink is appearance-free global linking of short tracklets at about 1.7 ms per image. GSI is Gaussian-process interpolation of missed detections at about 7.1 ms per image (MOT17). Both can be plugged into other trackers. The abstract claims SOTA on MOT17, MOT20, DanceTrack and KITTI but gives no numbers. Code: github.com/dyhBUPT/StrongSORT — [StrongSORT arXiv 2202.13514](https://arxiv.org/abs/2202.13514)

**SportsMOT paper (240 videos, >150K frames, >1.6M boxes; basketball, volleyball, football; YOLOX detector trained COCO→CrowdHuman→SportsMOT) — test-set HOTA / IDF1 / AssA / MOTA / DetA** — [SportsMOT arXiv 2304.05170 (HTML v2)](https://arxiv.org/html/2304.05170v2)

| Tracker (train split) | HOTA | IDF1 | AssA | MOTA | DetA |
|---|---|---|---|---|---|
| FairMOT (Train) | 49.3 | 53.5 | 34.7 | 86.4 | 70.2 |
| QDTrack (Train) | 60.4 | 62.3 | 47.2 | 90.1 | 77.5 |
| CenterTrack (Train) | 62.7 | 60.0 | 48.0 | 90.8 | 82.1 |
| TransTrack (Train) | 68.9 | 71.5 | 57.5 | 92.6 | 82.7 |
| ByteTrack (Train) | 62.8 | 69.8 | 51.2 | 94.1 | 77.1 |
| OC-SORT (Train) | 71.9 | 72.2 | 59.8 | 94.5 | 86.4 |
| ByteTrack (Train+Val) | 64.1 | 71.4 | 52.3 | 95.9 | 78.5 |
| OC-SORT (Train+Val) | 73.7 | 74.0 | 61.5 | 96.5 | 88.5 |
| MixSort-Byte (Train+Val) | 65.7 | 74.1 | 54.8 | 96.2 | 78.8 |
| MixSort-OC (Train+Val) | 74.1 | 74.4 | 62.0 | 96.5 | 88.5 |

- In SportsMOT, IDF1 and AssA are lower than on MOT17 while DetA is high, so association is the main challenge. Fast, variable-speed player motion breaks the Kalman linear assumption. Appearance is "similar yet distinguishable" (jersey numbers). BoT-SORT is not benchmarked in the paper. No FPS is given for MixSort — [SportsMOT HTML](https://arxiv.org/html/2304.05170v2)

**Roboflow `trackers` evaluation (YOLOX detections for MOT17, SportsMOT and DanceTrack; oracle GT boxes for SoccerNet). HOTA / IDF1 / MOTA, default params; "n/a" means the value was missing from the extracted page** — [Roboflow trackers results](https://trackers.roboflow.com/latest/evaluations/results/)

| Tracker | SportsMOT test | SoccerNet test (oracle) | DanceTrack test | MOT17 test |
|---|---|---|---|---|
| SORT | 70.8 / 68.9 / 95.5 | 81.6 / 76.2 / 95.1 | 47.2 / 41.0 / 86.5 | 58.4 / 69.9 / 67.2 |
| ByteTrack | 73.0 / n/a / 96.4 | 84.0 / 78.1 / 97.8 | 53.3 / 53.6 / 90.3 | 60.1 / 73.2 / 74.1 |
| OC-SORT | 71.7 / 71.4 / 95.0 | 78.4 / n/a / 94.1 | 54.1 / n/a / 89.3 | 61.9 / 76.4 / 76.0 |
| C-BIoU | 73.1 / 72.6 / 96.7 | 82.6 / 76.6 / n/a | 56.7 / n/a / 92.2 | 63.0 / 79.1 / 77.4 |
| BoT-SORT | 73.8 / 73.4 / 96.9 | 84.5 / 79.3 / 96.6 | 57.8 / 57.9 / 92.2 | 63.7 / 78.7 / 79.2 |
| BoT-SORT + ReID | 75.5 / 75.2 / 97.0 | 84.3 / n/a / 96.5 | 57.0 / 57.1 / 92.1 | 63.9 / 78.9 / n/a |
| McByte | 76.9 (HOTA) | 85.0 (HOTA) | 67.2 / 68.6 / 92.5 | 64.1 / 79.7 / n/a |

- With tuned parameters, BoT-SORT + ReID reaches 77.8 HOTA / 78.5 IDF1 on SportsMOT and 88.4 / 84.4 on SoccerNet. Tuned OC-SORT reaches 74.0 / 75.4 on SportsMOT — [Roboflow trackers results](https://trackers.roboflow.com/latest/evaluations/results/)
- Roboflow's guidance: ByteTrack is the general default. BoT-SORT is recommended "for sports broadcasts and other footage with frequent camera movement" because CMC stabilises identities. ReID gains are smallest when targets look alike. McByte is for when ID consistency matters more than throughput, and it needs optional SAM/Cutie dependencies. C-BIoU is for when CMC is unavailable or harmful — [Roboflow trackers results](https://trackers.roboflow.com/latest/evaluations/results/)

**BoxMOT (SportsMOT val, HOTA / MOTA / IDF1; the detector is not named on the page; no FPS given)** — [BoxMOT README](https://github.com/mikel-brostrom/boxmot)
- occluboost 83.17 / 97.48 / 89.36; hybridsort 81.14 / 98.07 / 81.88; strongsort 79.80 / 97.31 / 80.27; deepocsort 79.51 / 97.94 / 79.59; botsort 76.93 / 98.11 / 78.30; ocsort 76.34 / 96.60 / 75.64; boosttrack 76.32 / 97.08 / 77.82; sfsort 75.73 / 98.39 / 72.99; bytetrack 67.93 / 97.25 / 76.90.
- BoxMOT requires `ultralytics>=8.4.58` and its CLI uses `--detector yolo26n`. It has an optional C++ backend and ReID train/eval tooling.

**Sports-specific trackers (open source)**
- Deep-EIoU: drops the Kalman filter and uses iterative scale-up Expansion-IoU plus deep features. It is online, with 77.2 HOTA on SportsMOT and 85.4 HOTA on SoccerNet-Tracking. Code: github.com/hsiangwei0903/Deep-EIoU — [Deep-EIoU arXiv 2306.13074](https://arxiv.org/abs/2306.13074)
- GTA (Global Tracklet Association, ACCV 2024 workshop): an offline, appearance-based splitter and connector used as plug-and-play refinement for any tracker. It reaches 81.04 HOTA on SportsMOT (SOTA claim) and lifts SoccerNet from 79.41 to 83.11 HOTA. Code: github.com/sjc042/gta-link — [GTA arXiv 2411.08216](https://arxiv.org/abs/2411.08216)
- Deep HM-SORT placed 3rd in the SoccerNet Tracking Challenge 2023 (search-snippet level only; numbers not verified) — [Deep HM-SORT arXiv 2406.12081](https://arxiv.org/pdf/2406.12081)
- SoccerNet-Tracking's own baselines improved from DeepSORT to FairMOT to ByteTrack (HOTA), but the full table was not retrieved — [SoccerNet-Tracking arXiv 2204.06918](https://arxiv.org/pdf/2204.06918)

**Conflicts between tables (flag in README)**
- ByteTrack on SportsMOT scores 62.8-64.1 HOTA in the [SportsMOT paper](https://arxiv.org/html/2304.05170v2), 73.0 in [Roboflow trackers](https://trackers.roboflow.com/latest/evaluations/results/), and 67.93 on val in [BoxMOT](https://github.com/mikel-brostrom/boxmot). The differences come from different detectors and splits.
- OC-SORT vs ByteTrack on SportsMOT: OC-SORT wins by about 9 HOTA in the SportsMOT paper and by 8.4 in BoxMOT. ByteTrack wins by 1.3 at default parameters in Roboflow trackers. On SoccerNet with oracle boxes, OC-SORT is the worst of the six (78.4) — [Roboflow trackers](https://trackers.roboflow.com/latest/evaluations/results/)

### Inferences
- For a README: tables from the same harness (Roboflow trackers, BoxMOT) consistently put BoT-SORT above ByteTrack on SportsMOT (+0.8 to +9 HOTA). Adding ReID gives a further +1.7 to +4 HOTA on SportsMOT, but almost nothing on SoccerNet with oracle boxes or on DanceTrack (look-alike targets).
- The roughly 5-point gap between native Ultralytics BoT-SORT and sports SOTA (Deep-EIoU 77.2, GTA 81.0) is mostly association quality. An offline GTA-style pass over BoT-SORT output is the cheapest way to close part of it without changing the online tracker.
- Trackers without ReID (ByteTrack, OC-SORT, BoT-SORT without ReID) run association on the CPU in milliseconds. FPS on a T4 or RTX 3050 will therefore be set by the YOLO detector, not the tracker.

### Gaps
- No published FPS or GPU-memory figures were found for BoT-SORT, Deep OC-SORT, StrongSORT, Deep-EIoU or GTA on a T4 or RTX 3050. BoxMOT and Roboflow trackers publish no FPS.
- AssA was not reported in the Roboflow or BoxMOT tables. Only the SportsMOT paper gives AssA.
- Per-sport (football vs basketball) breakdowns within SportsMOT were not retrieved.
- The BoxMOT detector and detection source (possibly near-oracle, given about 97-98 MOTA) are unstated, so its absolute numbers should not be compared with the paper tables.

## Q2. Why does camera motion compensation matter for broadcast pans, and how is it implemented in Ultralytics BoT-SORT?

### Takeaway
A broadcast pan or zoom moves every box in image coordinates. A constant-velocity Kalman prediction then lands away from the new detection, IoU matching fails, and IDs switch. CMC fixes this by estimating a per-frame global affine warp and applying it to the track states before matching. In Ultralytics this is `gmc_method` (default `sparseOptFlow`) in `botsort.yaml`. Deep OC-SORT and TrackTrack also support it, but **Deep OC-SORT defaults to `none`**.

### Cited Findings
- Ultralytics BoT-SORT CMC "applies an affine warp, estimated each frame, to the Kalman states before IoU matching". `gmc_method` options are `sparseOptFlow | orb | sift | ecc | none`, with `sparseOptFlow` as the default — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- Tuning tips: for a static camera, set `gmc_method: none` "to save a few ms/frame". For heavy camera motion, keep `sparseOptFlow`, because "`ecc` is more accurate but slower" — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- `botsort.yaml` defaults (verbatim): `track_high_thresh: 0.25`, `track_low_thresh: 0.1`, `new_track_thresh: 0.25`, `track_buffer: 30` ("higher handles occlusion, increases ID switches risk"), `match_thresh: 0.8`, `fuse_score: True`, `gmc_method: sparseOptFlow`, `proximity_thresh: 0.5`, `appearance_thresh: 0.8`, `with_reid: False` ("needs extra model and compute") and `model: auto` ("uses detector features if available") — [ultralytics botsort.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/trackers/botsort.yaml)
- `with_reid: True` enables appearance matching. `model: auto` "uses native YOLO detector features, adding minimal overhead" and falls back to `yolo26n-cls.pt` if the detector does not expose compatible features. A custom `.pt`, `.onnx` or `.engine` embedding model can be supplied, and ONNX ReID encoders (for example `yolo26n-reid.onnx`) auto-download. "ReID is disabled by default to minimize overhead" — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- `persist=True` tells the tracker that each frame continues the same sequence. Do not reuse tracker state across unrelated videos — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- As of `ultralytics` 8.4.63, Ultralytics ships BoT-SORT, ByteTrack, OC-SORT, Deep OC-SORT, FastTracker and TrackTrack. **TrackTrack (CVPR 2025) is now the default when no `tracker=` is passed.** CMC is configurable in BoT-SORT, Deep OC-SORT and TrackTrack, and absent in ByteTrack, OC-SORT and FastTracker. The docs point to BoT-SORT for "moving-camera footage" and to OC-SORT for "non-linear motion (sports…)" without ReID — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- Deep OC-SORT: "Moving camera: set `gmc_method: sparseOptFlow` (Deep OC-SORT defaults to `none`)". TrackTrack: "Fast camera motion: keep `gmc_method: sparseOptFlow` enabled" — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- Kalman linear-motion assumptions perform poorly on fast, variable-speed sports motion — [SportsMOT HTML](https://arxiv.org/html/2304.05170v2). Roboflow recommends BoT-SORT for broadcasts specifically because CMC improves ID stability. C-BIoU is the alternative when CMC is "unavailable or harmful" — [Roboflow trackers results](https://trackers.roboflow.com/latest/evaluations/results/)

### Inferences
- `track_buffer` is in frames. At 25 fps, the default of 30 is about 1.2 s and 75 to 125 is about 3 to 5 s. Raise it alongside CMC, because buffered tracks only survive a pan if their predicted position has been warped with the camera.
- CMC "can be harmful" (Roboflow) on hard broadcast cuts or replays and on frames dominated by moving players or crowd, because a global affine fit assumes mostly static background. A cheap guard is to reset the tracker on detected shot cuts. This is not from a source; treat it as a design suggestion.
- In some prior Ultralytics releases `botsort.yaml` was the default (from memory, not verified this session). Pin the Ultralytics version and pass `tracker="botsort.yaml"` explicitly so the README choice is reproducible.

### Gaps
- No measured ms-per-frame costs were found for `sparseOptFlow`, `orb`, `sift` and `ecc` on 1080p broadcast frames. The docs only say "a few ms/frame" for skipping CMC and that `ecc` is slower.
- No sports-specific ablation of CMC on/off (for example on SportsMOT with Ultralytics) was found.

## Q3. What keeps IDs persistent across occlusions and re-entries, and what are the failure modes?

### Takeaway
There are three levers, in increasing cost: (1) a longer `track_buffer` or occlusion window, (2) online appearance ReID (BoT-SORT `with_reid`, Deep OC-SORT, StrongSORT), and (3) offline tracklet stitching or global association (GTA, StrongSORT AFLink/GSI) plus domain anchors (team colour, jersey number). Each one breaks differently. Longer buffers raise false re-matches, ReID helps little with same-kit players, and offline linking needs the whole clip and good tracklets.

### Cited Findings
- Longer buffer: `track_buffer` controls how many frames a lost track is kept. "Higher value means more tolerance for occlusion" — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/). The yaml comment adds that it "increases ID switches risk" — [botsort.yaml](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/trackers/botsort.yaml). For long occlusions, FastTracker uses `occ_reappear_window` ("Frames a recently-occluded lost track stays preferentially re-findable"), to be raised together with `track_buffer` — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- Online ReID: Ultralytics advises "Look-alike crowds: turn on `with_reid: True` and raise `appearance_thresh` (e.g. 0.85+)". For Deep OC-SORT, raise `appearance_thresh` to 0.92-0.95 and `alpha_fixed_emb`, and enable ReID "only when ID swaps dominate errors" — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- ReID payoff on sports: +1.7 HOTA on SportsMOT at default settings (73.8 to 75.5) and roughly 0 on SoccerNet oracle (84.5 to 84.3). It hurts on DanceTrack at default settings (57.8 to 57.0) and only helps after tuning (60.8). Gains are smallest "when targets look alike" — [Roboflow trackers results](https://trackers.roboflow.com/latest/evaluations/results/). On DanceTrack, appearance-mixing MixSort-Byte (46.7 HOTA) is slightly worse than ByteTrack (47.1), so appearance helps more on SportsMOT than on uniform-outfit data — [SportsMOT HTML](https://arxiv.org/html/2304.05170v2)
- Offline global association: GTA splits tracklets containing several identities and merges tracklets of the same identity. It is plug-and-play for any tracker and lifts SoccerNet HOTA from 79.41 to 83.11 (SportsMOT 81.04) — [GTA arXiv 2411.08216](https://arxiv.org/abs/2411.08216). StrongSORT's AFLink links tracklets without appearance (+1.7 ms per image) and GSI fills gaps by Gaussian-process interpolation (+7.1 ms per image) — [StrongSORT arXiv 2202.13514](https://arxiv.org/abs/2202.13514)
- Occlusion-aware motion: OC-SORT's ORU rebuilds the trajectory over the occluded span to undo Kalman drift — [OC-SORT arXiv 2203.14360](https://arxiv.org/abs/2203.14360). Ultralytics OC-SORT tip: raise `track_buffer` "so OCR has more lost tracks to rebind" — [Ultralytics Track docs](https://docs.ultralytics.com/modes/track/)
- Mask-propagation tracking: McByte gives the top DanceTrack HOTA (67.2) and SportsMOT HOTA (76.9) in Roboflow's table, but needs SAM/Cutie dependencies — [Roboflow trackers results](https://trackers.roboflow.com/latest/evaluations/results/). Roboflow's basketball pipeline (RF-DETR-S detection, SAM2 tracking prompted with first-frame boxes) was tested only on short clips where all players are visible in frame 1. Longer clips "would need a component that re-prompts SAM2". SmolVLM2 jersey OCR reached only 56% out of the box — [Roboflow basketball blog](https://blog.roboflow.com/identify-basketball-players/) (details via search snippet)
- Team identity: Roboflow's soccer example clusters players into two teams with SigLIP crop embeddings, UMAP and KMeans — [roboflow/sports soccer example](https://github.com/roboflow/sports/tree/main/examples/soccer)

### Inferences
- **Failure modes to document:**
  - Long buffer plus CMC drift: a lost track keeps being predicted. On re-entry after a long pan, a different player standing near the predicted position steals the ID.
  - ReID with same-team kits: embeddings of teammates are near-identical, so ReID can swap teammates even though it fixes cross-team swaps. Appearance also changes with zoom (a wide shot gives tiny, blurry crops).
  - Offline stitching: needs the full clip, so it is not live. It inherits upstream errors (a wrong split or merge propagates) and adds a post-processing stage to maintain.
  - SAM2/McByte-style trackers are likely too heavy for a 4 GB RTX 3050 alongside a detector. This is an inference; no memory figure was found.
- A pragmatic stack for T4 or RTX 3050: Ultralytics BoT-SORT with CMC and `track_buffer` of about 60-150, optionally with `with_reid: True, model: auto` (near-free, since it reuses detector features). Then run an offline pass that merges tracklets using team cluster, jersey OCR (when available) and time/space gating.

### Gaps
- GTA failure modes and runtime are not described on the abstract page. The paper body was not read.
- No source quantified how ID-switch rate grows with `track_buffer` on broadcast sports.
- No VRAM numbers for SAM2 or McByte on consumer GPUs were found.

## Q4. How is a small, fast ball best detected in 1080p broadcast frames, and how is jitter or gap handled? What does each option cost?

### Takeaway
Full-frame 640 inference shrinks a distant ball to a few pixels. The practical open-source options, roughly in order of cost:
- **Higher `imgsz` (1280):** about 4x the pixels of 640.
- **Slicing (InferenceSlicer/SAHI):** a 2x2 grid costs about 4 forward passes per frame, and more with finer grids.
- **A dedicated single-class ball detector**, such as Roboflow `football-ball-detection`.
- **Temporal heatmap models (TrackNetV2/WASB):** low resolution (288x512) and multi-frame input. On broadcast soccer they are strong and fast (WASB soccer F1 88.3 at 55.7 FPS).

For jitter and gaps, simple motion-gated selection beats a Kalman filter in WASB's experiments. Then interpolate short gaps.

### Cited Findings
- Roboflow ball tutorial: YOLOv8x trained 50 epochs on DFL Bundesliga Kaggle frames, where 1080p frames were split 2x2 and each tile stretched to 640x640. It reached mAP@0.50 0.925 and mAP@0.5-95 0.57, with mostly false negatives, and is deployed as `football-ball-detection-rejhg/4` at `confidence=0.3` — [Roboflow ball tracking blog](https://roboflow.com/blog/tracking-ball-sports-computer-vision)
- Slicer config (verbatim): `sv.InferenceSlicer(callback, overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION, slice_wh=(w//2+100, h//2+100), overlap_wh=(100,100), iou_threshold=0.1)`. Slicing makes the ball "proportionally larger", and NMS removes duplicates from overlapping tiles. Slicing "reduces speed" because the model runs several times per frame (no timings given) — [Roboflow ball tracking blog](https://roboflow.com/blog/tracking-ball-sports-computer-vision)
- BallTracker: `deque(maxlen=10)` of ball centres; each frame it keeps the detection closest to the buffer centroid. It assumes one ball and physically plausible motion, and returns nothing on frames with no detection. Suggested (not implemented) extensions are a max-distance gate, position prediction when missed, and a recency-weighted centroid. Stated limits: blur and confusion with heads or confetti — [Roboflow ball tracking blog](https://roboflow.com/blog/tracking-ball-sports-computer-vision)
- Datasets and notebooks: soccer ball dataset at [universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg](https://universe.roboflow.com/roboflow-jvuqo/football-ball-detection-rejhg) with a `train_ball_detector.ipynb` Colab. There are also player, pitch-keypoint and basketball court-keypoint datasets and a jersey-OCR dataset. The README lists ball tracking as an open challenge — [roboflow/sports](https://github.com/roboflow/sports), [soccer example](https://github.com/roboflow/sports/tree/main/examples/soccer)
- Higher resolution: a third-party summary of a Roboflow football-AI video says ball-class accuracy improved when input went from 640 to 1280 (unconfirmed attribution), and the roboflow/sports player-detector training uses `--img 1280` — [WebSearch summary citing lilys.ai and roboflow/sports](https://lilys.ai/notes/63666)
- SAHI with Ultralytics: `AutoDetectionModel.from_pretrained(model_type="ultralytics", ...)` + `get_sliced_prediction(..., slice_height=256, slice_width=256, overlap_height_ratio=0.2, overlap_width_ratio=0.2)`. Each slice runs at model input resolution, so small objects get more pixels and peak memory stays low. **The guide is now marked "Deprecated: use the `tile` argument"** (built-in Ultralytics tiling). The docs give no runtime figures. Community notes: runtime scales with slice count, and slice size should match training-crop size — [Ultralytics SAHI guide](https://docs.ultralytics.com/guides/sahi-tiled-inference/)
- WASB (BMVC 2023, MIT, github.com/nttcom/WASB-SBDT): a 1.5M-parameter heatmap model. Input is 3 consecutive frames resized to 288x512. Soccer data is 1920x1080 at 25 fps. On basketball, the camera "frequently moves and zooms in rapidly" — [WASB arXiv 2311.05237 (HTML)](https://arxiv.org/html/2311.05237), [WASB-SBDT repo](https://github.com/nttcom/WASB-SBDT)
- WASB Table 2 (tau = 4 px): see the table below. The paper says it runs above 30 FPS on 4 of 5 datasets. Experiments used a 4x V100 server, and the GPU behind the FPS numbers is unstated — [WASB HTML](https://arxiv.org/html/2311.05237)

| Method | Soccer F1 | Soccer AP | Soccer FPS | Basketball F1 | Basketball AP | Basketball FPS |
|---|---|---|---|---|---|---|
| WASB (Step=3) | 88.3 | 83.6 | 55.7 | 80.6 | 71.5 | 30.2 |
| WASB (Step=1) | 88.2 | 86.2 | 23.6 | 82.6 | 77.1 | 22.3 |
| TrackNetV2 | 86.6 | 77.2 | 66.0 | 78.8 | 64.6 | 28.0 |
| MonoTrack | 85.2 | 78.6 | 58.0 | 80.8 | 65.3 | 32.1 |
| DeepBall-Large | 44.9 | 34.0 | 42.0 | 57.2 | 36.6 | 30.9 |
| BallSeg | 36.1 | 20.0 | 64.8 | 16.8 | 5.3 | 29.5 |

- WASB online tracking: predict p(t+1) = p(t) + v(t) + a(t)/2 from the last 3 positions, drop candidates beyond a distance threshold, then take the highest-confidence remaining candidate. **Kalman and particle filters "gave no improvement"**, and online tracking did not help on soccer or badminton — [WASB HTML](https://arxiv.org/html/2311.05237)
- TrackNetV4 (ICASSP 2025) adds motion-attention maps from frame differencing to TrackNetV2/V3. It was evaluated only on tennis and shuttlecock data — [TrackNetV4 arXiv 2409.14543](https://arxiv.org/abs/2409.14543), [project page](https://tracknetv4.github.io)
- Gap filling: StrongSORT's GSI (Gaussian-process interpolation) adds about 7.1 ms per image — [StrongSORT arXiv 2202.13514](https://arxiv.org/abs/2202.13514)

### Inferences
- **Cost model (relative to one 640 pass; no measured T4 or RTX 3050 numbers were found):**
  - `imgsz=1280` is about 4x the pixels and FLOPs, with higher activation memory.
  - A 2x2 slicer at 640 is about 4 passes. It can be batched on a T4. On a 4 GB RTX 3050, prefer a small/nano detector or FP16.
  - SAHI at 256 px with 0.2 overlap on 1080p is roughly 40 to 60 slices, which is impractical per frame on either GPU.
  - WASB at 288x512 with 3 frames is the cheapest per frame and fits easily in 4 GB (1.5M params).
- Recommended for a YOLO-based README: a dedicated single-class ball model at `imgsz` of about 1280, with slicing only as a fallback on frames where the ball is missed. This avoids paying 4x on every frame. Selection: motion-gated nearest-to-prediction (the WASB-style predictor or Roboflow centroid with a max-distance gate). Then a max-jump outlier rejection, then linear interpolation over short gaps only (for example up to about 10-15 frames at 25 fps), with longer gaps left empty. Linear interpolation is standard (for example pandas `interpolate(limit=...)`), but no sports-specific source was fetched for it.
- TrackNet-family frame-differencing ideas (V4) assume a mostly static camera. Under broadcast pans the background also "moves", so motion maps degrade. WASB's basketball numbers (moving or zooming camera) are the best evidence of how heatmap models behave under camera motion.
- Do not add a Kalman filter for the ball by default. WASB found no gain, and ball motion (kicks, bounces, passes) is highly non-linear. If smoothing is needed for rendering, apply it only to the drawn trail.

### Gaps
- No published FPS or VRAM figures for 1280-px YOLO or InferenceSlicer on a T4 or RTX 3050 were found.
- No direct accuracy comparison of 1280 full-frame vs 2x2 slicing for the same ball model was found.
- Details of Ultralytics' new built-in `tile` argument (parameters, overhead) were not retrieved. Only the deprecation notice was seen.
- The Roboflow tutorial reports no ball-tracking metrics (only detection mAP). No public basketball-broadcast ball model from Roboflow was confirmed in this session.
- WASB's distance threshold value and the GPU used for its FPS numbers are not stated in the read content.
