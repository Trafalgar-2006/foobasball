# Pitch/court registration and broadcast-robustness components for a football + basketball tracking pipeline (open-source, Colab T4, 2024-2026)

Scope reminder: the pipeline works only in image space today. It has no homography, no scene-cut or replay handling, and assigns goalkeepers by image-x proximity. Cameras: an elevated single sideline camera for football (pans, mild zoom, dugouts in foreground) and a low stands camera for basketball (pans, side view of hoops, crowd in foreground, score bug, replays). Licence target: AGPL-3.0. Research date: 2026-11-13.

## Q1. Football pitch registration: Roboflow 32-keypoint model vs SoccerNet-calibration methods (NBJW, PnLCalib, TVCalib); accuracy, T4 speed, partial-view failure, temporal smoothing

### Takeaway
The quickest licence-clean option is Roboflow's `football-pitch-detection.pt`: a YOLOv8x-pose model with 32 keypoints. The weights are AGPL-3.0 through Ultralytics and the `sports` code is MIT. Pair it with RANSAC homography, a reprojection-error gate, a minimum keypoint count and temporal smoothing. Roboflow is building exactly these pieces on unmerged branches, because `main` has none of them and its own roadmap lists "add smoothing to eliminate flickering". The best published accuracy comes from PnLCalib (GPL-2.0-or-later code, CC BY 4.0 weights; SN22 final score 79.5 vs TVCalib 54.8), but it costs 164-439 ms per frame. Use it on keyframes only. Avoid NBJW: its licence header says GPL v2 with no "or later" wording, and PnLCalib supersedes it.

### Cited Findings
**Roboflow `sports` (football)**
- The `roboflow/sports` repo is MIT-licensed, has about 5.5k stars, and was last pushed 2026-08-28. Its README lists "Camera calibration" as an open challenge needed "for extracting advanced statistics like player speed and distance traveled". — [roboflow/sports](https://github.com/roboflow/sports)
- Licence split, from the soccer README: the YOLOv8 detection and pitch models are "distributed under the AGPL-3.0 license", and the `sports` analytics code is MIT. — [examples/soccer/README.md](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md)
- Training data comes from the DFL Bundesliga Data Shootout Kaggle competition, processed into the Roboflow Universe dataset `football-field-detection-f07vi`. — [soccer README](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md); [Universe dataset](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi)
- `setup.sh` downloads `football-pitch-detection.pt` with `gdown` from Google Drive (id `1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf`). It also fetches the player and ball models and 5 sample clips. — [setup.sh](https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh)
- The pitch model was trained with `yolo task=pose mode=train model=yolov8x-pose.pt ... batch=16 epochs=100 imgsz=640 mosaic=0.0`. The notebook changes `kpt_shape=[17, 3]` to `kpt_shape=[32, 3]`. — [train_pitch_keypoint_detector.ipynb](https://github.com/roboflow/sports/blob/main/examples/soccer/notebooks/train_pitch_keypoint_detector.ipynb)
- `SoccerPitchConfiguration` is a fixed 120 m × 70 m template (`length=12000`, `width=7000` cm). Its other dimensions in cm: penalty box 4100 × 2015, goal box 1832 × 550, centre circle radius 915, penalty spot at 1100. It has 32 vertices. Vertices 14-17 all lie on the halfway line (x = length/2): the two touchline ends plus where the centre circle crosses the line. — [sports/configs/soccer.py](https://github.com/roboflow/sports/blob/main/sports/configs/soccer.py)
- `ViewTransformer` on `main` calls `cv2.findHomography(source, target)` with no method/RANSAC argument and raises `ValueError` if no matrix is returned. Points are mapped with `cv2.perspectiveTransform`. — [sports/common/view.py](https://github.com/roboflow/sports/blob/main/sports/common/view.py)
- The `RADAR` mode in `main.py` combines pitch keypoints, player detection (`imgsz=1280`), tracking and team classification, and builds a `ViewTransformer` every frame. The soccer README roadmap still lists, unchecked, "Add smoothing to eliminate flickering in RADAR mode." — [main.py](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py); [soccer README](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md)
- The Football AI notebook uses the hosted model `football-field-detection-f07vi/14`, loaded via `inference` with `ROBOFLOW_API_KEY`. It keeps only keypoints with `key_points.confidence[0] > 0.5` and then fits `ViewTransformer` against `CONFIG.vertices[filter]`. — [football-ai.ipynb](https://github.com/roboflow-ai/notebooks/blob/main/notebooks/football-ai.ipynb)
- Roboflow has unmerged football-analytics branches: `feat/soccer-analytics-speed-distance` and `feat/soccer-pr1-foundation` through `feat/soccer-pr8-pass-alternatives` (direction, speed, distance, pass network…). — [roboflow/sports branches](https://github.com/roboflow/sports/branches)
- Details of `sports/common/homography.py` on branch `feat/soccer-pr5-combo`:
  - `RansacViewTransformer` fits with `cv2.RANSAC` (`HOMOGRAPHY_RANSAC_REPROJ_THRESH = 10.0` px) when at least 4 points exist.
  - A post-fit mean-reprojection gate is applied for the metric (m/s) homography, and `DISPLAY_MIN_KEYPOINTS = 4`.
  - The keypoint accept mask is `(conf > 0.5) & (x > 1) & (y > 1)`, which drops undetected (0,0) points.
  - Correspondences for metric use default to confidence 0.9.
  - [homography.py @ feat/soccer-pr5-combo](https://github.com/roboflow/sports/blob/feat/soccer-pr5-combo/sports/common/homography.py)

**SoccerNet-calibration family**
- **NBJW** ("No Bells, Just Whistles", CVPRW 2024, pp. 3325-3334):
  - Calibrates against a 3D field model. Encoder-decoder nets output heatmaps for keypoints and for line extremities, and line intersections are added to the keypoint set.
  - Single-view and multi-view weights are released, fine-tuned on WC14 and TS-WorldCup.
  - [NBJW repo](https://github.com/mguti97/No-Bells-Just-Whistles); [CVPRW paper](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/html/Gutierrez-Perez_No_Bells_Just_Whistles_Sports_Field_Registration_by_Leveraging_Geometric_CVPRW_2024_paper.html)
- **NBJW licence:** the LICENSE header reads "GNU General Public License v2.0 … version 2, June 1991". GitHub's licence API returns `NOASSERTION`, and the last push was 2024-10-25. — [NBJW LICENSE](https://github.com/mguti97/No-Bells-Just-Whistles/blob/main/LICENSE)
- **PnLCalib** is the extension of NBJW. It was published in Computer Vision and Image Understanding (CVIU) vol. 267 (Apr 2026), article 104712; arXiv 2404.08401 v5 is dated 2026-03-10. 2026 updates add an α weighting in the PnL refinement and lens-distortion optimisation. 2025 updates add WorldPose fine-tuned weights and distributed training. — [arXiv 2404.08401](https://arxiv.org/abs/2404.08401); [PnLCalib repo](https://github.com/mguti97/PnLCalib)
- **PnLCalib licence:**
  - Code is `GPL-2.0-or-later`. The README states: "This makes the code compatible with GPLv3 and AGPLv3 projects."
  - All released weights are CC BY 4.0, "including commercial use, provided you give attribution". The base models were trained on SoccerNet-Calibration "under a research agreement that has since expired; the weights contain no footage and carry no further restrictions".
  - The `sn_calibration/` folder is "included for evaluation purposes only", and the HRNet files are MIT.
  - [PnLCalib README, License section](https://github.com/mguti97/PnLCalib)
- **PnLCalib model:** a modified HRNetV2-w48 for keypoints and a second one for lines, with heatmaps at half the input resolution. — [arXiv HTML v5](https://arxiv.org/html/2404.08401v5)
- **PnLCalib accuracy (SoccerNet).** JaC5 is the share of frames reprojected within 5 px; CR is completeness rate; FS = JaC5 × CR.
  - SN22-test-center: SV+PnL scores JaC5 80.6, JaC10 91.6, JaC20 93.7, CR 98.7, FS 79.5. TVCalib scores JaC5 54.8, CR 100, FS 54.8.
  - SN23-test (multi-view): MV+PnL scores JaC5 78.7, CR 78.4, FS 61.8, against 58.6 without PnL.
  - [arXiv HTML v5, Table I](https://arxiv.org/html/2404.08401v5)
- **PnLCalib accuracy (WC14 and TS-WorldCup).**
  - WC14 calibration: FS 85.9 for SV+PnL vs 39.9 for TVCalib.
  - WC14 homography: IoU-part mean 97.0, IoU-whole mean 93.4, projection error mean 0.60 m (median 0.42 m).
  - TS-WorldCup: IoU-whole mean 96.3, projection error mean 0.23 m.
  - [arXiv HTML v5, Tables II-III](https://arxiv.org/html/2404.08401v5)
- **PnLCalib runtime on SN23-test:**
  - 164 ms/frame with 1 RANSAC configuration and no PnL (FS 52.7).
  - 178 ms with PnL (FS 54.1).
  - 273 ms with 6 RANSAC configurations (FS 57.7).
  - 439 ms with 6 configurations × 3 keypoint subsets (FS 61.8).
  - Hardware: networks on an RTX 2080 Ti; calibration and optimisation on a Xeon Silver 4214 CPU. PnL adds about 8%. Time varies with the number of detected lines and the quality of initialisation.
  - [arXiv HTML v5, Table VI](https://arxiv.org/html/2404.08401v5)
- **PnLCalib failure modes:**
  - The SN23 drop is attributed to "close-up shots, where few or no landmarks are visible".
  - Fisheye shots from inside the goals fail.
  - A minimum of four visible keypoints is required.
  - It works from partial field views.
  - No temporal consistency is used; it is listed as future work.
  - [arXiv HTML v5](https://arxiv.org/html/2404.08401v5)
- **TVCalib** (WACV 2023) is MIT-licensed and was last pushed 2024-04-27. It uses a differentiable segment-reprojection objective, optimised iteratively over camera pose and focal length. Inference runs from a notebook plus a separately downloaded segmentation model. — [TVCalib repo](https://github.com/MM4SPA/tvcalib); [arXiv 2207.11709](https://arxiv.org/abs/2207.11709)
- **SoccerNet/sn-calibration** (the evaluation toolkit) has no licence detected by the GitHub API. — [sn-calibration](https://github.com/SoccerNet/sn-calibration)
- **SoccerNet Game State Reconstruction (`sn-gamestate`)** is GPL-3.0. TVCalib is the default calibrator. Since 2024-07-10 you can switch to `"pnlcalib"` or `"nbjw_calib"` in `soccernet.yaml`. Team affiliation is defined as left/right relative to the camera viewpoint. — [sn-gamestate](https://github.com/SoccerNet/sn-gamestate)
- The SoccerNet-GSR dataset has 200 clips of 30 s each, 9.37M annotated line points and 2.36M athlete pitch positions. Its GS-HOTA metric measures localisation as Euclidean distance in pitch coordinates. — [arXiv 2404.11335](https://arxiv.org/abs/2404.11335); [sn-gamestate README](https://github.com/SoccerNet/sn-gamestate)
- **Central/partial views:** close-up views of the centre of the field "often depict only line and circle markings", and most existing methods struggle on them. Magera et al. (2025) derive points and lines from circle correspondences to complement keypoint detectors there. — [arXiv 2504.20052](https://arxiv.org/abs/2504.20052)

**Temporal smoothing literature**
- **BHITK** (Claasen & de Villiers, Expert Systems with Applications 2024):
  - Relates each frame's homography to the next through an affine transform, with explicit keypoint uncertainty, using a two-stage Kalman filter.
  - It "enables less sophisticated and less computationally expensive methods to outperform the state-of-the-art approaches in most homography evaluation metrics".
  - It also releases refined WC14/TS-WorldCup annotations (CARWC).
  - [arXiv 2311.10361](https://arxiv.org/abs/2311.10361)
- **BoT-SORT** builds camera-motion compensation into the tracker. This is the same frame-to-frame motion estimate you need to carry a homography forward between keypoint frames. — [arXiv 2206.14651](https://arxiv.org/abs/2206.14651)
- **ProCC** (CVPRW 2024) points out that homography-only registration ignores non-planar elements (goals, baskets) and lens distortion, which motivates full camera calibration. — [arXiv 2404.09807](https://arxiv.org/abs/2404.09807)

**T4 speed reference**
- Ultralytics publishes T4 TensorRT10 latencies for YOLO26 pose models at 640 px: n 1.8 ms, s 2.7, m 5.0, l 6.5, x 12.2 ms. The x model takes 565 ms on CPU (ONNX). The page has no YOLOv8-pose T4 table. — [Ultralytics pose docs](https://docs.ultralytics.com/tasks/pose/)

### Inferences
- **The main-branch fit has no outlier rejection.** `main`'s `ViewTransformer` passes no method flag to `cv2.findHomography`, so it fits every accepted point by plain least squares; the [OpenCV `findHomography` docs](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html#ga4abc2ece9fab9398f2e560d53c8c9780) give method 0 as the default. One mislocated keypoint skews the whole minimap. The cheap fix is the one on Roboflow's branch: `cv2.findHomography(src, dst, cv2.RANSAC, 10.0)`, a mean-reprojection gate, and at least 4 accepted points.
- **Midfield views can be degenerate.** With an elevated sideline camera panned to midfield, the confident keypoints may be only vertices 14-17. All four lie on the halfway line, so any homography from them is degenerate. Add a non-collinearity check: reject the fit if the accepted points' convex-hull area is small or the matrix is ill-conditioned. Then fall back to the last good homography, carried forward by camera-motion compensation. Central views are also where Magera et al. say most methods fail.
- **Recommended smoothing (simplest that works):**
  - Each frame, project the 32 template vertices into the image with the current accepted homography.
  - EMA-smooth those projected points, using alpha around 0.2-0.4 at 25 fps, the same order as Roboflow's 0.3 for velocity.
  - Refit the homography from the smoothed points. This avoids averaging raw matrix entries, which is ill-behaved.
  - On frames that fail the gate, update the last homography with BoT-SORT-style motion compensation: H_t = H_{t-1} · A_t⁻¹, where A_t is the image-to-image motion. Expire it after N frames, e.g. 1-2 s.
  - Reset all smoothing state on shot cuts (see Q4).
  - BHITK is the principled Kalman version if more is needed.
- **The template size biases real-world metres.** The Roboflow template is 120 × 70 m. On a real pitch of, say, 105 × 68 m, metres along the length are overstated by up to about 14% (120/105). `SoccerPitchConfiguration` is a dataclass with `length` and `width` fields, so set them to the venue's real dimensions when known.
- **Speed on a T4:** YOLOv8x-pose at 640 px is in the same size class as YOLO26x-pose (12.2 ms with TensorRT FP16). Expect very roughly 15-40 ms/frame in plain PyTorch FP16 on a T4; this is an estimate, not measured. Running pitch keypoints every 2-5 frames and carrying the homography forward with motion compensation keeps registration cheap next to the 1280-px player detector.
- **PnLCalib on a T4:** it needs two HRNetV2-w48 nets plus CPU optimisation, at 164-439 ms/frame on 2080 Ti + Xeon. Colab's 2 vCPUs will likely be slower. Treat it as keyframe-only (about 1-2 Hz), or as an offline "teacher" to pseudo-label frames for fine-tuning the YOLO pitch model on your own camera.
- **Licence triage for an AGPL-3.0 project:**
  - Roboflow YOLOv8 weights (AGPL-3.0) and `sports` code (MIT): OK.
  - PnLCalib code (GPL-2.0+) and weights (CC BY 4.0, attribution required): OK.
  - TVCalib (MIT) and sn-gamestate (GPL-3.0): OK.
  - NBJW: a GPL-2.0-only licence is generally incompatible with (A)GPLv3 under FSF guidance (check the [FSF licence list](https://www.gnu.org/licenses/license-list.html)). Use PnLCalib instead.
  - sn-calibration (no licence): do not vendor it; at most use it locally for evaluation.
- **Value / compute / effort (estimates):**

| Component | Value | Colab T4 cost | Effort |
|---|---|---|---|
| Roboflow 32-kpt YOLOv8x-pose + RANSAC + gate + EMA + hold-last | High: unlocks minimap, metrics, GK side, field filtering | ~15-40 ms/frame, or less if run every Nth frame | 0.5-1 day |
| Camera-motion propagation (BoT-SORT-style sparse optical flow / ECC affine) | Medium-high: bridges keypoint dropouts and degenerate midfield views | Low (CPU, small images) | 0.5 day |
| PnLCalib (keyframes, or as offline teacher) | Medium: better accuracy and partial views | ~0.2-0.5 s per keyframe on 2080 Ti-class hardware; more on Colab | 2-4 days |
| TVCalib | Low: lower accuracy than PnLCalib and an iterative optimiser | High | Skip |
| NBJW | n/a | n/a | Skip (licence; superseded) |

### Gaps
- No published accuracy (mAP or reprojection error) was found for Roboflow's `football-pitch-detection` model. The Universe model page was not fetched.
- The licences of the Universe dataset `football-field-detection-f07vi` and of the underlying DFL Bundesliga Data Shootout (Kaggle competition rules) were not verified. Competition terms may restrict non-competition use: **flag as possibly non-commercial until checked**.
- No measured T4 runtime was found for the Roboflow pitch model or for PnLCalib.
- Code availability and licence of BHITK (Kalman homography) and of Magera et al. 2025 were not verified.
- NBJW's weight licence is not stated anywhere checked. Only the first lines of its LICENSE were read; no "or later" wording appeared there.
- Roboflow's RANSAC/speed branches are unmerged. Their maturity and test coverage are unknown.
- Accuracy for a single elevated sideline camera that pans and zooms (rather than a broadcast main camera) is not reported by any source found.

## Q2. Basketball court registration: open court keypoint models (Roboflow, koppolusameer YOLO11n, AnzeZ YOLO11m) and accuracy on non-NBA courts

### Takeaway
Every open basketball court keypoint model found derives from Roboflow's Universe dataset `basketball-court-detection-2`, which is NBA-centred. None reports accuracy on non-NBA or FIBA courts. The AGPL-licensed HF model (koppolusameer, YOLO11n, 48 keypoints) has no index-to-court map. The better-documented AnzeZ YOLO11m checkpoint has no licence at all. Roboflow's own models are hosted behind an API key. The practical route is to train a YOLO11s/m-pose on `basketball-court-detection-2`, plus a few hundred labelled frames from your own venue, on a Colab T4. Map it with `sports@feat/basketball`'s `CourtConfiguration`, which has NBA **and FIBA** presets.

### Cited Findings
- The `roboflow/sports` README lists the Universe dataset `basketball-court-detection-2` for basketball court keypoints. — [roboflow/sports](https://github.com/roboflow/sports); [Universe dataset](https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2)
- **RF-DETR Keypoint tutorial** (Roboflow blog, Piotr Skalski, 2026-06-26):
  - Trains on `basketball-court-detection-2` (version 19), which has **33 court landmarks** (lane corners, line intersections).
  - Labelling rules: mark a landmark visible when it is in frame; mark it occluded when hidden but geometrically known; skip it when off-screen. These map to COCO v=2/1/0.
  - The blog says RF-DETR is "Apache 2.0 licensed" and that a Colab T4 is sufficient for training. It reports no accuracy or speed numbers.
  - [Roboflow blog: train RF-DETR keypoint](https://roboflow.com/blog/train-rf-detr-keypoint)
- **3-second-violation tutorial** (Roboflow blog, Bodner & Skalski, 2025-07-22):
  - Uses a "YOLOv11 keypoint model" on dataset/model version 13. Homography comes from associating detected keypoints with the expected template ones, and missed or occluded keypoints are reprojected from court coordinates.
  - It mentions no temporal smoothing, gives no accuracy or FPS figures, and does not discuss non-NBA courts, partial views or camera angles.
  - Zone checks use ankle keypoints, falling back to the bottom-centre of the box.
  - [Roboflow blog: 3-second violation](https://roboflow.com/blog/detect-3-second-violation-ai-basketball)
- **The 3-second notebook:**
  - Uses `COURT_DETECTION_MODEL_ID = "basketball-court-detection-2/10"` via `inference.get_model(..., api_key=ROBOFLOW_API_KEY)`, with detection confidence 0.3 and keypoint confidence 0.5.
  - Installs `git+https://github.com/roboflow/sports.git@feat/basketball_radar` and fits `ViewTransformer` against `np.array(CONFIG.vertices)[filter]`.
  - [basketball 3-second notebook](https://github.com/roboflow-ai/notebooks/blob/main/notebooks/basketball-ai-automatic-detection-of-3-second-violations.ipynb)
- **The 2025 "detect, track and identify" notebook:**
  - Uses `basketball-court-detection-2/14`, with confidence 0.3 and anchor-keypoint confidence 0.5, and `CourtConfiguration(league=League.NBA, measurement_unit=MeasurementUnit.FEET)`.
  - Installs `sports.git@feat/basketball`. Its sample clips come from Game 1 of the 2025 NBA Playoffs (Celtics vs Knicks).
  - [basketball detect-track-identify notebook](https://github.com/roboflow-ai/notebooks/blob/main/notebooks/basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb)
- **Where the basketball code lives:** `main` has no basketball module (`sports/configs/` holds only `soccer.py`). Basketball code is on branches `feat/basketball` and `feat/basketball_radar`. — [roboflow/sports branches](https://github.com/roboflow/sports/branches)
- **Court presets in `sports@feat/basketball` `config.py`** (`League` enum = NBA, FIBA; values in cm):

| Dimension | NBA | FIBA |
|---|---|---|
| Court | 2865 × 1524 | 2800 × 1500 |
| Three-point arc radius | 724 | 675 |
| Three-point straight section | 424 | 330 |
| Sideline to three-point line | 91 | 90 |
| Paint | 488 × 579 | 490 × 580 |
| Free-throw line distance | 457 | 460 |
| Restricted-area radius | 122 | 125 |
| Rim diameter | 46 | 45 |
| Baseline to rim centre | 160 | 157 |

  Source: [config.py @ feat/basketball](https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/config.py)
- **HF `koppolusameer/yolo11n-basketball-court-keypoints`:**
  - Licence AGPL-3.0; a fine-tune of `yolo11n-pose.pt`; outputs a "48-slot court skeleton" in pixel coordinates.
  - The card says converting to court coordinates "requires an index->court-location map", which is not provided.
  - `best.pt` is 7.9 MB; 580 downloads; updated 2026-06-20.
  - [model card](https://huggingface.co/koppolusameer/yolo11n-basketball-court-keypoints)
- **Its training set**, `koppolusameer/basketball-keypoint-detection-yolov8`, is tagged MIT on HF. Its `README.roboflow.txt` says it was exported from Roboflow (`basketball-court-detection-2 - vdataset basketball-court-detection-2-btzpp`) on 2026-06-20, with 850 images. — [HF dataset](https://huggingface.co/datasets/koppolusameer/basketball-keypoint-detection-yolov8)
- **HF `AnzeZ/basketball-court-yolo11m-pose`:**
  - No model card and no licence tag. `best.pt` is 43.4 MB.
  - `args.yaml`: `yolo11m-pose.pt`, data `basketball-court-detection-2-19`, `imgsz=640`, `epochs=80`, `batch=16`, `mosaic=0.0`, `fliplr=0.0`.
  - Final row of `results.csv`, assuming the standard Ultralytics column order (header not retrieved): pose mAP50 0.994, pose mAP50-95 0.947, box mAP50-95 0.924. Cumulative training time is 2,296 s on an unspecified GPU.
  - [repo](https://huggingface.co/AnzeZ/basketball-court-yolo11m-pose); [args.yaml](https://huggingface.co/AnzeZ/basketball-court-yolo11m-pose/blob/main/args.yaml); [results.csv](https://huggingface.co/AnzeZ/basketball-court-yolo11m-pose/blob/main/results.csv)
- **KaliCalib** (ACM MMSports 2022 basketball calibration challenge):
  - An encoder-decoder estimates keypoints "sampled with perspective-aware constraints" and also regresses **basket positions**. Heavy augmentation makes it "robust to different arenas".
  - Mean squared error is 4.7× lower than the challenge baseline.
  - [arXiv 2209.07795](https://arxiv.org/abs/2209.07795)
- **Amateur footage** (2025 bachelor's thesis, from the search-result summary; page not fetched): a pipeline using a Roboflow court-keypoint model plus single-view homography for shot locations hit poor court-line visibility, camera motion, occlusion and domain shift, which "reduced homography stability". — [Theseus thesis](https://www.theseus.fi/handle/10024/909540)

### Inferences
- **Keypoint order matches the template.** The Roboflow notebooks index `config.vertices` directly with the model's keypoint mask. So for the Roboflow model/dataset versions (v10/v14), keypoint index i equals `CourtConfiguration.vertices[i]`. Train on the same dataset and the `sports@feat/basketball` template can be used without a hand-made map. Check that your dataset version's keypoint count matches the number of vertices.
- **Keypoint counts conflict between versions.** The RF-DETR blog's dataset version has 33 landmarks; the koppolusameer fork has 48 slots. Check `data.yaml` `kpt_shape` before reusing any template. The koppolusameer model is unusable for homography until someone writes its 48-index map.
- **Non-NBA courts:**
  - Use `League.FIBA`. The FIBA arc is 0.49 m shorter in radius than the NBA arc, and the corner straight section is 0.94 m shorter. Keypoints sitting on the 3-point line therefore land at different court coordinates, and using the NBA template on a FIBA court corrupts the homography.
  - Detection itself may also degrade on gyms with multiple overlapping line sets, different floor colours or crowd-occluded sidelines. No accuracy data exists, so plan to label 100-300 frames from the actual venue and fine-tune.
  - Keep `fliplr=0.0` (as AnzeZ did) unless you define a `flip_idx`: horizontal flips swap the semantic left and right keypoints.
- **Low stands camera:**
  - The far sideline and the baseline corners are often hidden by the crowd in the foreground. Paint corners, free-throw-line ends and 3-point/baseline intersections on the visible half will carry the fit.
  - The view is grazing, so pixel errors on the far side become large court-coordinate errors. Use RANSAC and a reprojection gate, and require keypoints from both near and far sides (spread) before accepting a homography.
  - Mask the score bug region before keypoint inference if it overlaps court lines. This is an unverified heuristic.
- **Licence:**
  - The hosted Roboflow models (`get_model` with an API key) are a cloud dependency, not redistributable weights.
  - koppolusameer weights are AGPL-3.0: compatible.
  - AnzeZ weights have no licence: do not redistribute; you can reproduce them by training yourself with the same `args.yaml`.
  - Self-trained Ultralytics weights fall under AGPL-3.0: compatible.
- **Value / compute / effort (estimates):**

| Component | Value | Colab T4 cost | Effort |
|---|---|---|---|
| Train YOLO11s/m-pose on `basketball-court-detection-2` + own frames, with `fliplr=0`, `mosaic=0` | High | Training under 1 h on a T4 (AnzeZ's 80 epochs took ~38 min on an unknown GPU). Inference ≈ YOLO26m-class at ~5 ms TensorRT. | 1-2 days including labelling |
| `sports@feat/basketball` `CourtConfiguration` (FIBA preset) + `ViewTransformer` with RANSAC | High | Negligible | 0.5 day |
| koppolusameer YOLO11n as-is | Low until an index map exists | ~2 ms | 0.5-1 day to write the map |
| KaliCalib-style basket regression | Medium for rim location | n/a | Code/licence unknown |

### Gaps
- No accuracy figures were found for any open basketball court-keypoint model on non-NBA (FIBA, college or amateur) courts, nor any cross-venue evaluation.
- The licence of Universe `basketball-court-detection-2` was not verified (page not fetched). The HF fork's MIT tag may not match the upstream licence: **provenance unresolved**.
- Whether the Roboflow hosted model versions (v10, v13, v14) can be exported as weights, and under what licence, is unknown.
- RF-DETR Keypoint licensing for the X-Large size was taken only from the blog's general "Apache 2.0" statement. Size-specific licences were not checked.
- The cause of the 33-vs-48 keypoint discrepancy (dataset versions vs fork) was not resolved.
- KaliCalib code availability and licence were not checked.

## Q3. What registration enables: radar/minimap, real-world speed/distance, goalkeeper/side assignment, rim location, shot location and 2-vs-3-point classification, filtering people outside the field

### Takeaway
A gated, smoothed homography turns image positions into field coordinates. That directly enables a minimap, side-aware goalkeeper assignment, and field-of-play filtering (dugouts, benches, crowd). It also gives court-distance-based 2-vs-3-point labels using known constants (NBA arc 7.24 m, FIBA 6.75 m). Speed and distance are feasible only with strong temporal smoothing: even the best registration has about 0.2-0.6 m mean projection error. The rim is above the floor plane, so it needs 3D calibration or direct rim detection rather than the floor homography.

### Cited Findings
- **Minimap:** Roboflow's `RADAR` mode draws player positions, from pitch detection plus tracking plus team classification, on a top-down pitch (`draw_pitch`). — [soccer README](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md); [main.py](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py)
- The Football AI notebook adds a pitch Voronoi control map (`draw_pitch_voronoi_diagram_2`) on top of the homography. — [football-ai.ipynb](https://github.com/roboflow-ai/notebooks/blob/main/notebooks/football-ai.ipynb)
- SoccerNet frames the "minimap" (2D top-view positions plus identities) as the target of Game State Reconstruction, motivated by uses "such as estimating the total distance covered by players or understanding team tactics". — [arXiv 2404.11335](https://arxiv.org/abs/2404.11335)
- **Speed and distance on Roboflow's unmerged branch** (`feat/soccer-pr5-combo`):
  - Speed comes from per-track Kalman velocity at the feet anchor projected through the homography, with EMA display smoothing (alpha 0.3).
  - Distance comes from moving-average/median-smoothed pitch trajectories with a maximum physical step cap.
  - [speed.py](https://github.com/roboflow/sports/blob/feat/soccer-pr5-combo/examples/soccer/speed.py); [kinematics.py](https://github.com/roboflow/sports/blob/feat/soccer-pr5-combo/sports/common/kinematics.py); [homography.py](https://github.com/roboflow/sports/blob/feat/soccer-pr5-combo/sports/common/homography.py)
- **Registration error floor:** state-of-the-art single-frame registration still has 0.60 m mean (0.42 m median) projection error on WC14 and 0.23 m on TS-WorldCup (PnLCalib SV+PnL). — [arXiv HTML v5](https://arxiv.org/html/2404.08401v5)
- **Goalkeeper heuristic today** (Roboflow, image space): take each team's centroid of player bottom-centre pixel coordinates, then assign each goalkeeper to the nearer centroid. — [football-ai.ipynb](https://github.com/roboflow-ai/notebooks/blob/main/notebooks/football-ai.ipynb); [main.py `resolve_goalkeepers_team_id`](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py)
- SoccerNet-GSR labels team affiliation as left or right relative to the camera viewpoint, which is a pitch-side notion. — [sn-gamestate README](https://github.com/SoccerNet/sn-gamestate)
- **Basketball zones:** the 3-second tutorial reconstructs the paint from the court homography, reprojecting missed keypoints. It checks occupancy in image space with ankle keypoints and notes that a bottom-of-box anchor fails when one foot is in the paint. — [Roboflow 3-second blog](https://roboflow.com/blog/detect-3-second-violation-ai-basketball)
- **Constants for 2-vs-3 classification:** the arc radius, straight corner section, sideline-to-3PT distance and baseline-to-rim-centre for NBA and FIBA are in `sports@feat/basketball` `config.py` (see Q2). — [config.py](https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/config.py)
- `sports@feat/basketball` `tools.py` has a `ShotEventTracker` with `ShotType` (NONE/JUMP/LAYUP) and `ShotEvent` (START/MADE/MISSED), using consecutive-frame thresholds (e.g. `JUMP_SHOT_MIN_CONSECUTIVE_FRAMES = 3`). No 2PT/3PT type appears in the portion read. — [tools.py](https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/tools.py)
- **The rim is off the floor plane:** KaliCalib regresses basket positions separately from court keypoints, and ProCC stresses that homography methods leave out non-planar objects such as baskets and goals. — [arXiv 2209.07795](https://arxiv.org/abs/2209.07795); [arXiv 2404.09807](https://arxiv.org/abs/2404.09807)
- **3PT vs mid-range is the hardest boundary:** an NCAA shot-zone model trained on about 8,000 labelled shots, with 7 zones, "struggled to distinguish between three-pointers and mid-range shots". This comes from the search-result summary; the page was not fetched. — [Towards AI article](https://pub.towardsai.net/computer-vision-enabled-basketball-analytics-c00c68217e35)
- **Precedent for ordering:** a deployed broadcast badminton system removed replays and other redundant broadcast parts **before** tracking, then computed distance covered, average speed and heatmaps. — [arXiv 2308.12199](https://arxiv.org/abs/2308.12199)

### Inferences
- **Goalkeeper and side assignment (replaces image-x):**
  - Project players and goalkeepers to pitch coordinates. For each team, take the median pitch-x of its outfield players.
  - Assign each goalkeeper to the team whose median x is on the same half as the keeper, i.e. the team defending the goal nearest the keeper.
  - Persist that team-to-side mapping per half: it changes only at half-time, so it can be voted over many frames.
  - Unlike image-x, this is invariant to camera pan and perspective.
- **Field-of-play filter:**
  - Football: drop detections whose projected feet fall outside [-3, L+3] × [-3, W+3] m. Dugouts and benches sit beyond the touchline.
  - Basketball: use about [-1, L+1] × [-1, W+1] m. The crowd in the foreground of a low stands camera projects off-court.
  - Require persistence over several frames and only filter when the homography passed its gate, because errors are largest at the image edges.
  - Margins are guesses; tune them per venue.
- **Speed and distance:**
  - A 0.3-0.6 m per-frame position jitter at 25 fps would show up as 7-15 m/s of fake speed. Positions must be smoothed (median plus moving average over about 0.3-0.5 s) before differentiating.
  - Cap per-step displacement at a physiological maximum (about 10-11 m/s for elite sprinters; a guess, verify).
  - Report distance only over frames with a valid homography, with no gaps across cuts or replays.
  - Fix the template dimensions to the real venue (see Q1).
- **2-vs-3-point classification:**
  - At the shot START event, take the shooter's feet (ankle keypoints, else bottom-centre) in court coordinates.
  - Compute the distance d to the rim-centre floor projection, which sits `baseline_to_rim_center` from the baseline at court centre-width.
  - Label 3PT if d > `three_point_arc_radius`, or if the shooter is in the corner band beyond the `sideline_to_three_point_line` zone near the baseline. Otherwise label 2PT.
  - Flag shots as "uncertain" within about ±0.3-0.5 m of the line, given the cited projection-error floor.
  - The rim's image location is not needed for this. For rim pixel location (make/miss logic), detect the rim directly or use 3D calibration.
- **Value / compute / effort (estimates):**

| Feature | Value | Notes / effort |
|---|---|---|
| Minimap | High demo value | Near-free once the homography exists; 0.5 day |
| GK and side assignment in pitch coordinates | Fixes a known bug | 0.25 day |
| Out-of-field filter | High for dugout and crowd false positives | 0.25 day |
| Speed and distance | Medium | Accuracy-limited; 1 day including smoothing and validation |
| 2/3PT classification | Medium | Depends on shot detection; 0.5 day after court homography |

### Gaps
- No open benchmark was found that validates single-camera broadcast speed/distance against ground truth (e.g. GPS/EPTS). Accuracy of these metrics is unquantified.
- No published source was found for homography-based out-of-field filtering. It is a straightforward inference, not a cited method.
- Roboflow's speed/distance and basketball shot code sits on unmerged feature branches; stability is unknown.
- Rim height and 3D rim localisation constants were not verified in the configs read; only rim diameter and baseline-to-rim-centre were seen.

## Q4. Scene-cut, replay and close-up handling: TransNetV2, PySceneDetect, AutoShot, replay-logo detection, shot-type classification; licences and speed

### Takeaway
- Shot boundaries are a solved, permissively licensed problem:
  - PySceneDetect (BSD-3-Clause, CPU): AdaptiveDetector F1 91.6 on BBC at frame-exact tolerance.
  - TransNetV2 (MIT, GPU-light 48×27 input): F1 96.2 on BBC and 77.9 on ClipShots in its own evaluation.
- Replay and close-up detection is not: no maintained open model was found for basketball or this kind of footage.
- The cheapest robust approach is a "registrable wide view" gate built from the field-keypoint count and homography validity. Combine it with shot boundaries (and optionally score-bug or logo template matching) to pause tracking and reset or re-associate IDs.

### Cited Findings
- **TransNetV2:**
  - MIT-licensed; last push 2023-12-04.
  - Its F1 in the repo's own re-evaluation is ClipShots 77.9, BBC Planet Earth 96.2, RAI 93.9, beating TransNet v1 and Tang et al. on the first two.
  - A PyTorch inference port exists. Its README says weight conversion needs `tensorflow==2.1`; official inference also lists TF 2.1.
  - [TransNetV2 repo](https://github.com/soCzech/TransNetV2); [inference-pytorch](https://github.com/soCzech/TransNetV2/tree/master/inference-pytorch); [arXiv 2008.04838](https://arxiv.org/abs/2008.04838)
- **TransNetV2 inference details:**
  - Frames are rescaled by ffmpeg to **48×27** RGB and processed in sliding **100-frame windows**, keeping predictions for the middle 50 (25:75).
  - `predictions_to_scenes(threshold=0.5)`.
  - Outputs `scenes.txt` plus per-frame scores from two heads (single-frame and all-frames-of-transition).
  - [inference/transnetv2.py](https://github.com/soCzech/TransNetV2/blob/master/inference/transnetv2.py); [inference README](https://github.com/soCzech/TransNetV2/tree/master/inference)
- **AutoShot** (CVPRW 2023):
  - MIT repo, last push 2023-04-18. Neural architecture search over 3D ConvNets and Transformers.
  - The SHOT dataset has 853 short videos and 11,606 shot annotations, with 2,716 boundaries in 200 test videos.
  - F1 is +4.2% over TransNetV2 on SHOT and +1.1/+0.9/+1.2% on ClipShots/BBC/RAI.
  - The model checkpoint is distributed via a Baidu pan link (data also on Google Drive), and the README is evaluation-script oriented.
  - [AutoShot repo](https://github.com/wentaozhu/AutoShot)
- **PySceneDetect:** BSD-3-Clause. Detectors: `ContentDetector`, two-pass `AdaptiveDetector` ("handles fast camera movement better"), `ThresholdDetector` (fades), `HashDetector` and `HistogramDetector`. — [PySceneDetect README](https://github.com/Breakthrough/PySceneDetect)
- **PySceneDetect benchmark** (v0.7 defaults, frame-exact tolerance; mean wall-clock seconds per video):

| Dataset | Detector | F1 | Recall | Precision | s/video |
|---|---|---|---|---|---|
| BBC | AdaptiveDetector | 91.59 | 87.12 | 96.55 | 36.12 |
| BBC | ContentDetector | 86.69 | | | |
| AutoShot | AdaptiveDetector | 73.86 | | | 3.52 |
| ClipShots hard cuts | AdaptiveDetector | 55.75 | | | 1.81 |
| ClipShots hard cuts | ContentDetector | 55.84 | | | |
| ClipShots fades | HistogramDetector (best) | 75.33 | | | |

  A parameter sweep found the best overall setting to be `AdaptiveDetector(adaptive_threshold=3.5, window_width=3, min_scene_len=0.6s)`, with mean F1 76.3. Source: [benchmark/README.md](https://github.com/Breakthrough/PySceneDetect/blob/main/benchmark/README.md)
- **SoccerNet-v2** defines **camera shot segmentation with boundary detection** and **replay grounding** tasks over 500 broadcast games (about 300k annotations), with baselines. — [arXiv 2011.13367](https://arxiv.org/abs/2011.13367)
- **Replay logo transitions** (classical literature; search-result summaries, pages not fetched):
  - Broadcasters bracket replays with logo transitions, usually 10-30 frames of a "flying or varying" logo, detectable with optical-flow or template features. — [Tong et al., ELCVIA](https://elcvia.cvc.uab.cat/article/download/v7-n1-tong-liu-u/171)
  - SURF-based matching of repeated logo patterns covered 28 logo-transition types across 6 sport genres. — [Matching logos for slow-motion replay detection](https://bvbvf1.bib-bvb.de/vufind/PrimoRecord/cdi_ieee_primary_6288154)
- **Lightweight CNN** for shot classification plus replay detection, designed to be robust to broadcaster, logo-design and editing variations (Javed & Khan, FITEE 2022; search-result summary). — [FITEE 10.1631/FITEE.2000414](https://journal.hep.com.cn/fitee/EN/10.1631/FITEE.2000414)
- **Close-ups break registration:** PnLCalib attributes failures to close-ups with few or no landmarks and requires at least 4 visible keypoints. Central close-ups show only lines and circles. — [arXiv HTML v5](https://arxiv.org/html/2404.08401v5); [arXiv 2504.20052](https://arxiv.org/abs/2504.20052)
- **Replay removal precedes tracking** in a deployed real-time broadcast analytics system (badminton, PBL 2019). — [arXiv 2308.12199](https://arxiv.org/abs/2308.12199)
- **Shot-type classifier building block:** SigLIP crop embeddings are already in Roboflow's team-classification stack (SigLIP → UMAP → KMeans). — [soccer README](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md)

### Inferences
- **Recommended gating stack (lowest effort first):**
  1. **Shot boundaries:** run PySceneDetect `AdaptiveDetector` with the swept parameters as a CPU pre-pass (BSD-3, about an hour to integrate). Add TransNetV2 if replay wipes or dissolves are missed: it handles gradual transitions, and AdaptiveDetector's fade F1 is poor at 23.96 on ClipShots.
  2. **"Registrable wide view" gate per frame:** require at least 4 non-collinear keypoints with confidence > 0.5, a RANSAC reprojection error under about 10 px, and a sane homography (field area in image > X%, consistent with the previous frame's homography). Add a green-pixel ratio for football if needed. This doubles as close-up and replay detection, because replays and close-ups are mostly tight shots.
  3. **Basketball replays:**
     - Template-match the broadcaster's replay logo or wipe. A few hand-cropped templates from the same broadcast suffice, since logos persist for a season per the classical literature.
     - Optionally check score-bug presence or absence in its fixed region. Many broadcasts hide or alter it during replays; this is unverified for your footage.
     - Optionally detect slow-motion from duplicate or near-duplicate frame statistics.
  4. **Optional shot-type classifier:** a linear probe on SigLIP embeddings over about 200 labelled frames (wide / close-up / crowd / replay). This is a cheap upgrade if the rules in step 2 misfire.
- **Tracking and ID policy:**
  - At a hard cut into a non-registrable view: pause tracking and freeze tracks; do not create IDs.
  - Back in a wide view after a short gap (a few seconds): re-associate by field position plus team colour/appearance in court coordinates, which is pan-invariant. Otherwise reset IDs.
  - Always reset the homography smoother and the motion-compensation state at cuts.
  - Never integrate distance or speed across cuts.
- **Licences:** PySceneDetect (BSD-3), TransNetV2 (MIT) and AutoShot (MIT) are all AGPL-compatible. AutoShot's checkpoint comes only via Baidu pan, which is awkward for a Colab notebook, and its gain over TransNetV2 on broadcast data is small (+0.9 F1 on BBC). Prefer TransNetV2.
- **Compute on a T4:** TransNetV2 sees 48×27 frames, so its cost is tiny next to the detectors (estimate; no published FPS verified). PySceneDetect is CPU-only. The gate in step 2 reuses the keypoint inference already being run. Its marginal cost is near zero.
- **TransNetV2 setup friction:** official inference pins TF 2.1, which current Colab Python cannot install. Plan on the PyTorch port with converted weights: convert once in an old environment, or use a community-converted checkpoint after verifying it. Budget about half a day.
- **Value / compute / effort (estimates):**

| Component | Value | Cost | Effort |
|---|---|---|---|
| PySceneDetect AdaptiveDetector | High: cuts break tracking and homography | CPU | ~1 h |
| Keypoint/homography "wide view" gate | High: handles close-ups and most replays | ~0 extra | 0.5 day |
| TransNetV2 (PyTorch) | Medium: gradual transitions and replay wipes | Low GPU | 0.5 day |
| Logo / score-bug template matching | Medium for basketball replays | CPU | 0.5 day |
| SigLIP shot-type probe | Low-medium | Low | 0.5-1 day including labelling |
| AutoShot | Low incremental value | n/a | Skip |

### Gaps
- No FPS or throughput figure for TransNetV2 or AutoShot was verified. The TransNetV2 paper PDF could not be read in this session, and the repo READMEs give none.
- No open, licence-clear, maintained model was found for replay detection or broadcast shot-type classification for basketball. Classical logo-transition papers come with no code found.
- SoccerNet-v2 camera-shot and replay annotations are football-only, and their access terms (SoccerNet video NDA) were not verified: **treat as research-only / non-commercial until checked**.
- Whether the target basketball broadcast hides its score bug or shows a "REPLAY" tag during replays is footage-specific and unverified.
- The PySceneDetect and TransNetV2 numbers use different evaluation protocols (PySceneDetect at frame-exact tolerance), so the BBC F1s (91.6 vs 96.2) are not directly comparable.
- The availability and provenance of community PyTorch TransNetV2 weights or pip packages were not verified.
