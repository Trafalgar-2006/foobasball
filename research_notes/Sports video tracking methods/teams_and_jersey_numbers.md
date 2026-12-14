# Unsupervised Team Classification and Jersey Number Recognition in Broadcast Sports Video (2024-2026, open source, T4 / 4 GB RTX 3050 targets)

## Team classification: jersey-color vs embedding approaches, failure modes, goalkeeper/referee handling, temporal voting

### Takeaway
Both families work when the kits are clearly different. Embedding clustering (SigLIP + UMAP(3) + KMeans(2), from Roboflow `sports`) is the de-facto open-source default and the strongest public baseline. Hand-crafted color (torso ROI mean color in CIELAB + KMeans k=2) reaches about 91.5% team accuracy in a published soccer pipeline and costs almost nothing. Goalkeepers and referees are almost never clustered with the players: they are split off by a detector class (or a third cluster) and assigned by geometry (nearest team centroid or the penalty area). Fitting once per video on strided frames, then smoothing per track, is the standard way to stabilise labels.

### Cited Findings
**Embedding approach (Roboflow `sports` TeamClassifier)**
- Uses `google/siglip-base-patch16-224` (`SiglipVisionModel`). The embedding is the mean of `last_hidden_state` tokens, reduced with `umap.UMAP(n_components=3)` and clustered with `KMeans(n_clusters=2)`. The API is `fit(crops)` then `predict(crops)`, `batch_size=32`, and the device defaults to `'cpu'`. The class takes crops as input and does not crop internally — [roboflow/sports team.py](https://raw.githubusercontent.com/roboflow/sports/main/sports/common/team.py)
- In the soccer example, the classifier is fit on player crops from frames sampled with `STRIDE = 60`, using player detection at `imgsz=1280`. Only `PLAYER_CLASS_ID` crops are used. Class IDs: ball 0, goalkeeper 1, player 2, referee 3 — [roboflow/sports examples/soccer/main.py](https://raw.githubusercontent.com/roboflow/sports/main/examples/soccer/main.py)
- Roboflow's basketball pipeline reuses the same SigLIP → UMAP(3D) → KMeans(2) recipe. It samples one frame per second and crops only the central part of each box ("we do not use the full detection bounding box for cropping"). The whole pipeline (RF-DETR + SAM2 + SigLIP + number recognition) runs at about 1–2 FPS on a T4, with SAM2 as the bottleneck — [Roboflow blog: Identify basketball players](https://roboflow.com/blog/identify-basketball-players)

**Color approach**
- PlayerTV (soccer, Norwegian Eliteserien) takes the mean color of a torso ROI. It trims 1/3 from each side, 1/4 from the top and 1/2 from the bottom to avoid grass, then runs k-means with k=2. The cluster closest to a known home-kit color is labelled home. CIELAB beat weighted RGB by 3.9%, and post-processing added about 2%. Overall team accuracy was 91.5% (CIELAB) vs 87.6% (weighted RGB) — [PlayerTV, arXiv 2407.16076](https://arxiv.org/html/2407.16076v1)
- PlayerTV failure modes: "challenging light conditions make weighted RGB perform worse than CIELAB". On one hard video, weighted RGB fell to 76.2% team accuracy. Occlusion and noise from other players are also cited — [PlayerTV](https://arxiv.org/html/2407.16076v1)
- A 2026 soccer CV paper uses plain K-Means (k=2) on the RGB vectors of player pixels. It works without labels but "depends on the teams' kit colors" — [arXiv 2604.08722](https://arxiv.org/pdf/2604.08722) (search-snippet level only; full text not read)

**Learned / contrastive and supervised alternatives**
- Koshkina et al. (CVPRW 2021) train a contrastive embedding network from scratch, unsupervised, using k-means pseudo-labels. It reaches 94% team accuracy after one frame and 97% within 500 frames (~17 s). It "outperforms prior unsupervised approaches by a substantial margin" (baseline numbers are not on the abstract page). Evaluated on hockey — [arXiv 2104.10068](https://arxiv.org/abs/2104.10068); [CVF PDF](https://openaccess.thecvf.com/content/CVPR2021W/CVSports/papers/Koshkina_Contrastive_Learning_for_Sports_Video_Unsupervised_Player_Classification_CVPRW_2021_paper.pdf)
- Associative Embedding (game-agnostic team discrimination) uses an ICNet variant for pixel-wise team embeddings followed by clustering. It needs pixel-level team labels to train — [arXiv 1907.01058](https://ar5iv.labs.arxiv.org/html/1907.01058) (as characterised in the search result for 2104.10068)
- The SoccerNet GSR 2024 winner (Constructor.tech, GS-HOTA 63.81 vs baseline 23.36) uses **OSNet trained on 111 uniform classes** as a TeamID embedder. That is supervised kit-ID features, not off-the-shelf ReID — [SoccerNet 2024 results, arXiv 2409.10587](https://arxiv.org/pdf/2409.10587); [arXiv 2504.06357](https://arxiv.org/html/2504.06357v1)
- Constructor.tech's team logic:
  - Clusters athletes within 30 m of the pitch-center X into **3 clusters**: the two largest are teams, the smallest is referees.
  - Assigns each athlete by minimum cosine distance.
  - Decides left/right by a per-frame vote on each cluster's mean X ("majority vote count").
  - Finds goalkeepers by clustering athletes inside the penalty areas after removing those close to the team/referee clusters.
  - No standalone team-accuracy figure is reported.
  - Raw tracking runs at up to 80 FPS on an RTX 3080 Ti laptop GPU with FP16 TensorRT/DeepStream.
  - [arXiv 2504.06357](https://arxiv.org/html/2504.06357v1)
- Another GSR 2024 team trained a Siamese network for box embeddings. It clustered them "globally for the video" with several KMeans k values, then used a Random Forest on game-context and field-position features to pick the clustering and assign roles. This scored lower GS-HOTA — [arXiv 2409.10587](https://arxiv.org/pdf/2409.10587)
- The SoccerNet GSR target defines team as "left or right w.r.t. the camera viewpoint", and roles as player / goalkeeper / referee / other. Team and jersey number are only scored for players and goalkeepers — [sn-gamestate](https://github.com/SoccerNet/sn-gamestate); [arXiv 2409.10587](https://arxiv.org/pdf/2409.10587)

**Goalkeepers and referees**
- Roboflow `resolve_goalkeepers_team_id`: computes each team's centroid from players' bottom-center anchors and gives each goalkeeper the team of the nearer centroid (`0 if dist_0 < dist_1 else 1`). Referees are never clustered: they come from the detector's referee class and are drawn in a fixed color — [roboflow/sports main.py](https://raw.githubusercontent.com/roboflow/sports/main/examples/soccer/main.py)
- The basketball detector includes a referee class, but the post does not explain how referees are excluded from clustering — [Roboflow basketball blog](https://roboflow.com/blog/identify-basketball-players)

### Inferences
- Pick SigLIP + UMAP + KMeans as the default. It is already packaged, used in two public Roboflow pipelines, and needs no kit-color priors. Keep a CIELAB torso-mean + KMeans fallback for CPU-only or 4 GB runs. The fallback is a few lines of OpenCV/sklearn with near-zero cost; PlayerTV's 91.5% is the reference point.
- Similar kits, and shadow/sunlit pitch halves, are where pure color breaks: one dimension of mean color collapses. SigLIP features also encode pattern, sleeves and shorts, so they should be more robust, but **no source gave a head-to-head number** (see Gaps).
- Resource cost: SigLIP-base is about 90M parameters. That is an inference from "base" ViT-B/16 sizing; the parameter count was not verified in a source. It fits comfortably on a T4 and on a 4 GB 3050 in fp16 at batch 32. UMAP adds a CPU dependency (`umap-learn` + numba) and is the heaviest install item in the recipe.
- Exclude goalkeepers and referees *before* fitting KMeans(2), as Roboflow does by fitting only on `PLAYER_CLASS_ID`. Otherwise a distinct-colored keeper or referee can hijack a cluster. If the detector has no GK/referee classes, use k=3 and take the smallest cluster as referees (Constructor.tech pattern).
- Temporal voting: no source quantified per-track majority voting for team labels. Fit-once-per-video plus per-track majority (or exponential smoothing) of `predict()` outputs is the low-cost fix for motion blur and occlusion flicker. The Koshkina 94%→97% gain from more frames shows that more samples help.

### Gaps
- No published head-to-head accuracy of SigLIP+UMAP+KMeans vs HSV/Lab color vs OSNet ReID on the same soccer data. Roboflow publishes no team-accuracy number.
- No quantitative failure analysis for similar kits, motion blur or goalkeepers found for the Roboflow TeamClassifier. Evidence is anecdotal or absent.
- No source measured the accuracy gain from per-track temporal voting for team labels.
- SigLIP inference latency per crop on a T4 was not found in a primary source.

## Jersey number recognition: EasyOCR vs PaddleOCR vs PARSeq/STR vs SoccerNet challenge pipelines vs small VLMs

### Takeaway
Generic OCR is weak on broadcast jerseys: in PlayerTV, PaddleOCR got 30.6% and EasyOCR 11.3% top-1 per tracklet. Strong results come from tracklet-level pipelines with fine-tuned recognizers:
- Koshkina & Elder (legibility filter + ViTPose torso crop + PARSeq + aggregation): 87.45% test / 79.31% challenge.
- Single-stage ViT digit classifiers: up to 85.6% challenge.
- 2023 winners using STR ensembles or CLIP + voting: 92.85% / 90.95% challenge.

Small VLMs are poor zero-shot: SmolVLM2 got 56% on NBA crops, 86% after fine-tuning, and was beaten by a 93% ResNet classifier.

### Cited Findings
**SoccerNet Jersey Number benchmark**
- 2,853 tracklets in total, plus a 1,211-tracklet challenge set. Classes are 1–99 plus "-1" (not visible), and the metric is tracklet accuracy. The task is hard because of "low resolution and high motion blur", and numbers may be visible in only a small subset of the frames — [SoccerNet 2023 results, arXiv 2309.06006](https://arxiv.org/pdf/2309.06006); [sn-jersey](https://github.com/SoccerNet/sn-jersey)
- 2023 leaderboard: ZZPM 92.85, UniBw Munich-VIS 90.95, zzzzz 88.08, Mike Azatov 82.05, MT-IOT 81.7 … random baseline 3.93 — [sn-jersey](https://github.com/SoccerNet/sn-jersey)
- **ZZPM (winner, 92.85)**:
  - DBNet++ text detection to filter out training images without numbers (kept only boxes with confidence ≥ 90).
  - Heavy augmentation, including multi-frame image overlay (found helpful).
  - An ensemble of STR models (SVTR-tiny, SVTR-small, SATRN, NRTR, ASTER), fused by vote.
  - [arXiv 2309.06006](https://arxiv.org/pdf/2309.06006)
- **UniBw Munich (90.95 challenge / 90.09 test)**:
  - Ensemble of two CLIP models fine-tuned on pseudo-labels.
  - The pseudo-labels came from zero-shot labelling of the SoccerNet ReID images with CLIP ViT-L/14 (no human labels). They avoided the challenge labels because of label noise.
  - Tracklet majority vote over frames with probability > 70%.
  - [arXiv 2309.06006](https://arxiv.org/pdf/2309.06006)
- Other 2023 entries:
  - Video-transformer multi-task digit heads: 87.37%.
  - Detection + manual patch cleaning + majority: 77.77.
  - ESRGAN upscaling + pose keypoints + body orientation + quality ranking: 76.05 test / 75.17 challenge.
  - "Most teams" used text detection (DBNet++/MMOCR/DeepSolo/YOLO), then a fine-tuned PP-OCRv3/PaddleOCR recognizer, then tracklet majority voting.
  - [arXiv 2309.06006](https://arxiv.org/pdf/2309.06006)
- 2024: no standalone jersey challenge was found. Jersey numbers were scored inside Game State Reconstruction (GS-HOTA):
  - The baseline's MMOCR (not fine-tuned) was named a bottleneck.
  - Teams moved to YOLOv8 with 0–99 classes, 0–9 digit detectors merged into numbers, or WideResNet direct recognition.
  - One team's two-stage CLIP method got 0.78 tracklet accuracy, plus GPT-4o refinement.
  - [arXiv 2409.10587](https://arxiv.org/pdf/2409.10587)
- The GSR 2024 winner uses a ResNet-18-based classifier (17M params) on **32×32** crops. One head predicts the leading digit (1–9 or none) and the other the second digit (0–9). It was trained on about 70k images with no box annotations. Tracklets are split and merged by jersey/team consistency. No standalone accuracy was reported — [arXiv 2504.06357](https://arxiv.org/html/2504.06357v1)

**Koshkina & Elder 2024, "A General Framework for Jersey Number Recognition in Sports Video"**
- Results: 91.4% on hockey images and 87.4% on soccer tracklets — [arXiv 2405.13896](https://arxiv.org/abs/2405.13896)
- Pipeline:
  - Centroid-ReID features with a Gaussian fit to drop outlier or occluded frames.
  - ResNet34 legibility classifier (trained on hockey, fine-tuned on soccer).
  - ViTPose shoulder/hip keypoints → torso crop (+5 px padding).
  - PARSeq STR.
  - Heuristic tracklet consolidation.
  - [repo](https://github.com/mkoshkina/jersey-number-pipeline); [paper HTML](https://arxiv.org/html/2405.13896v1)
- SoccerNet test / challenge comparison: Gerke 32.57/35.79; Vats (multi-task) 46.73/49.88; Li 47.85/50.60; Vats (transformer) 52.91/58.45; Balaji 68.53/73.77; **Koshkina 87.45/79.31** — [paper HTML Table 9](https://arxiv.org/html/2405.13896v1)
- Ablations:
  - PARSeq off-the-shelf 80.51% → hockey fine-tuned 83.90% → soccer fine-tuned 87.45% (soccer test).
  - Removing ReID outlier filtering: −2.89 (to 84.56%).
  - Probabilistic aggregation 85.22% vs heuristic 87.45%. Removing the two-digit bias gives 86.79%; removing the confidence threshold gives 85.38%.
  - Legibility classifier accuracy is about 94.5–94.8% (ResNet18/34/ViT on hockey).
  - [paper HTML](https://arxiv.org/html/2405.13896v1)
- Practicality:
  - Each sub-model (SAM optimizer, Centroid-ReID, ViTPose, PARSeq) gets its own conda environment, set up by `setup.py`, on PyTorch 1.9.0.
  - Weights are on Google Drive and OneDrive.
  - License is **CC BY-NC 3.0** (non-commercial).
  - No runtime or GPU figures.
  - [repo](https://github.com/mkoshkina/jersey-number-pipeline)

**Single-stage ViT (Grad, CVPRW 2025)**
- "Single-Stage Uncertainty-Aware Jersey Number Recognition in Soccer": a ViT on full player crops with no jersey detector, a digit-aware head, Dirichlet uncertainty, and confidence-filtered tracklet aggregation.
- Results: ViT-S 82.74% test; ViT-B 86.37 test / 83.52 challenge; ViT-B (200M-image data) 85.62 challenge; +SoccerNet fine-tuning 88.27 test / 85.41 challenge.
- "digit-compositional approaches consistently outperform independent classifiers".
- Code: github.com/lukaszgrad/uncertainty-jnr. No runtime reported.
- [project page](https://lukaszgrad.github.io/jnr/)

**PARSeq (recognizer)**
- 23.833M params (encoder 21.4M), 3.255 GFLOPs, median 14.87 ms (hardware unstated).
- 95.95% combined STR-benchmark accuracy.
- `torch.hub.load('baudm/parseq','parseq',pretrained=True)`; `parseq_tiny` is also available.
- Training input `img_size=[32,128]`. Apache-2.0, Python ≥ 3.9, PyTorch ≥ 2.0.
- [baudm/parseq](https://github.com/baudm/parseq)

**Off-the-shelf OCR (EasyOCR / PaddleOCR)**
- PlayerTV soccer, per tracklet: PaddleOCR 30.6% top-1 / 35.7% top-5; EasyOCR 11.3% / 12.3%. PaddleOCR is "by a factor of three" better.
- 0% OCR on a poor-lighting video. Numbers are often absent from clips.
- About 1 FPS with EasyOCR run greedily on all crops of all frames, on a V100.
- [PlayerTV](https://arxiv.org/html/2407.16076v1)

**Small VLMs**
- Roboflow (NBA 2025 playoffs, 3.6k number crops, heavily class-imbalanced: "8" ×315 vs "6" ×8): SmolVLM2 base 56%, fine-tuned 86%, **ResNet-32 classifier 93%**.
- Association: RF-DETR number boxes are matched to SAM2 player masks with IoS ≥ 0.9, numbers are read every 5 frames, and a number is confirmed after 3 consecutive identical reads. T4 at about 1–2 FPS overall.
- [Roboflow basketball blog](https://roboflow.com/blog/identify-basketball-players)
- A separate Roboflow mini-test (about 80 annotated images): fine-tuned SmolVLM2 got 5/6 numbers vs 3/6 for the base model. The quantized fine-tuned model took 23.14 s vs 27.97 s for the base on a few frames (the frame count is inconsistent in the post) — [Roboflow: base vs fine-tuned SmolVLM2 OCR](https://roboflow.com/blog/base-vs-fine-tuned-smolvlm2-ocr)
- No published zero-shot jersey-number accuracy for Florence-2 or Qwen2-VL/Qwen2.5-VL was found (search: [results](https://playground.roboflow.com/models/compare/florence-2-vs-qwen-vl) were general comparisons only). CLIP ViT shows usable zero-shot shirt-number ability, which UniBw exploited for pseudo-labelling — [arXiv 2309.06006](https://arxiv.org/pdf/2309.06006)

### Inferences
- Ranking by evidence:
  1. Fine-tuned STR ensembles or CLIP + vote (≈91–93%, but research-grade ensembles).
  2. Fine-tuned single-stage ViT or Koshkina pipeline (≈79–86% challenge).
  3. Fine-tuned small CNN digit classifier (93% on NBA crops; the GSR winner uses 32×32 ResNet-18).
  4. Fine-tuned small VLM (86%).
  5. Off-the-shelf PARSeq inside a good pipeline (80.5%).
  6. PaddleOCR (30.6%) ≫ EasyOCR (11.3%) when used raw on tracklets.
- Off-the-shelf PARSeq gives 80.51% *inside* the Koshkina pipeline (legibility + pose crop + aggregation) vs 30.6% for raw PaddleOCR in PlayerTV. That gap suggests that crop selection and aggregation matter as much as the recognizer. The datasets differ, so this is directional only.
- Koshkina's code is the most complete public reference, but it is impractical as a dependency: four conda envs, PyTorch 1.9, Drive-hosted weights, and a CC BY-NC license. Reimplement its *ideas* (legibility gate, torso crop, confidence-thresholded vote with a two-digit bias) instead.
- VLM memory (inferred from parameter counts, not measured in a source): Qwen2-VL-2B / SmolVLM2-2.2B in fp16 need about 4.5 GB or more for weights alone. They are unlikely to fit a 4 GB RTX 3050 without 4-bit quantization, though they are fine on a T4 (16 GB). Florence-2-base (~0.23B) and SmolVLM2-256M/500M are the only VLMs plausible on 4 GB. Roboflow's timing (tens of seconds for a few frames) shows VLM per-crop latency is far above PARSeq's ~15 ms.
- Basketball is easier than soccer wide shots because the numbers are larger relative to the box. Roboflow's 93% ResNet result should not be expected to transfer to soccer broadcast wide shots.

### Gaps
- No same-dataset head-to-head of EasyOCR vs PaddleOCR (PP-OCRv4/v5) vs PARSeq on SoccerNet jersey crops.
- No published zero-shot or fine-tuned accuracy for Florence-2, Qwen2-VL or Qwen2.5-VL on jersey numbers.
- No runtime or GPU-memory numbers for the Koshkina pipeline, the Grad ViT, or the 2023 winners.
- No standalone 2024 or 2025 SoccerNet jersey leaderboard was found. 2024 folded jersey numbers into GSR.
- The proportion of "-1" (illegible) tracklets in SoccerNet was not found in the sources read.
- PaddleOCR / EasyOCR model sizes and dependency weight were not verified from primary sources in this pass.

## Minimal practical recipe for jersey numbers (and teams) on a free T4 / 4 GB RTX 3050 in broadcast wide shots

### Takeaway
Make the most of the few legible frames, not the recognizer.
1. Read numbers only on tracked players whose box is tall enough and passes a cheap legibility gate.
2. Crop the torso (keypoints if available, else a fixed upper-body fraction).
3. Run a light recognizer: PARSeq-tiny/PARSeq via torch.hub, or a fine-tuned small digit-head CNN if labels exist.
4. Aggregate per track with a confidence-thresholded vote, and output "unknown" when evidence is weak.

For teams, use SigLIP + UMAP + KMeans fit once per video, with GK/referee classes excluded and per-track majority.

### Cited Findings
- Tracklet aggregation details that matter: a confidence threshold and a two-digit bias. Removing them costs 2.1 and 0.7 points — [Koshkina paper](https://arxiv.org/html/2405.13896v1)
- Probability-thresholded majority vote (> 70%) over a tracklet underpins the 90.95% CLIP entry — [arXiv 2309.06006](https://arxiv.org/pdf/2309.06006)
- Roboflow confirms a number only after 3 consecutive identical reads, sampled every 5 frames. Number association uses IoS ≥ 0.9 — [Roboflow basketball](https://roboflow.com/blog/identify-basketball-players)
- A legibility filter and outlier removal are core stages, and removing outlier filtering costs 2.89 points — [Koshkina paper](https://arxiv.org/html/2405.13896v1)
- Off-the-shelf PARSeq reaches 80.51% on SoccerNet test inside a gated pipeline. Fine-tuning on soccer adds about 7 points — [Koshkina paper](https://arxiv.org/html/2405.13896v1)
- PARSeq costs ~23.8M params and ~15 ms per crop, and loads from torch.hub — [baudm/parseq](https://github.com/baudm/parseq)
- Very low-resolution crops can still be classified: the GSR winner uses 32×32 crops with a two-head digit classifier — [arXiv 2504.06357](https://arxiv.org/html/2504.06357v1)
- Single-stage, detector-free ViT recognition on full player crops reaches 83.5–85.6% challenge with code available — [Grad CVPRW 2025](https://lukaszgrad.github.io/jnr/)
- Avoid running OCR on every crop of every frame: PlayerTV's greedy EasyOCR approach gave about 1 FPS on a V100 — [PlayerTV](https://arxiv.org/html/2407.16076v1)
- The SAM2-based basketball pipeline runs at only about 1–2 FPS on a T4, so a box tracker (ByteTrack etc.) should replace SAM2 when speed matters — [Roboflow basketball](https://roboflow.com/blog/identify-basketball-players)

### Inferences
- Recommended T4 recipe, in order of added cost:
  1. **Team**: Roboflow `TeamClassifier` on SigLIP-base crops.
     - Fit on player-class crops from strided frames (stride 30–60; the official example uses 60), taking the central or torso part of each box.
     - Predict per detection, then take the per-track majority.
     - Goalkeepers go to the nearest team centroid, and referees stay a separate class.
     - CPU/4 GB fallback: CIELAB torso-mean + KMeans(2) with grass trimming.
  2. **Jersey gate**: skip boxes under ~60–80 px tall. This threshold is a heuristic, not sourced; tune it per video.
     - Cheapest legibility proxy: recognizer confidence. Better: a small ResNet18 legibility classifier if a few hundred labelled crops can be made.
  3. **Torso crop**: shoulder/hip keypoints, from YOLO-pose (assumed lighter than ViTPose; not benchmarked here) or ViTPose, padded about 5 px. Without pose, use roughly the top 15–55% of the box height.
  4. **Recognizer**: PARSeq via torch.hub (`parseq` or `parseq_tiny`) with output restricted to digits, length ≤ 2. Read every N frames (e.g., 5) to bound cost.
  5. **Aggregate**: vote only over reads above a confidence threshold, prefer two-digit strings, require ≥ K agreeing reads (e.g., 3), else emit "unknown". Optionally restrict to the known roster.
  6. **Upgrade path** if time allows: fine-tune PARSeq or a ResNet digit-head classifier on SoccerNet jersey tracklets. That is the largest single sourced gain (+7 points for PARSeq).
- Mark VLMs as optional or offline only. They fit a T4 but are slow per crop and weak zero-shot (56% for SmolVLM2 base). On a 4 GB 3050 only sub-1B models (Florence-2-base, SmolVLM2-256M/500M) are plausible, and their jersey accuracy is unmeasured.
- Treat the Koshkina full pipeline (four envs, PyTorch 1.9, CC BY-NC) and the 2023 STR ensembles as impractical to adopt directly on Colab or a 4 GB laptop. Cite them as the design rationale for the lightweight recipe.
- Expect many players in broadcast wide shots to stay "unknown". Reporting -1 / unknown honestly is correct behaviour under the SoccerNet metric, which rewards it when the number is not visible.

### Gaps
- No measured end-to-end FPS or VRAM for a PARSeq-based jersey pipeline on a T4 or 4 GB card was found.
- No source gives an empirically validated minimum box height or pixel size for legible jersey digits in broadcast soccer.
- The YOLO-pose vs ViTPose trade-off for torso cropping in sports was not benchmarked in any source found.
