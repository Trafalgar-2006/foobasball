# Fixing ball/rim and made/missed shot detection on a new basketball broadcast domain (open source, free Colab T4, 2024-2026 sources)

Context for the writer: the existing pipeline is a YOLO11s fine-tuned on NBA broadcast frames (classes ball, ball-in-basket, player, player-shooting, referee, rim). It is run on an Indian junior-championship broadcast filmed from a low camera in the stands. In 12 of 14 made field goals, the ball was never detected near the rim in the 5 s before the basket. The rim was found in only 4-57% of frames. Upscaled hoop-crop re-detection recovered nothing. The shot logic works when the ball is visible, so the failure is perception under domain shift, not the event logic.

## Q1. Auto-labelling and domain adaptation with open-vocabulary detectors (Grounding DINO, OWLv2, YOLO-World, Florence-2, SAM2/SAM3), the pseudo-label to fine-tune loop, licences and T4 runtime

### Takeaway
I found no published zero-shot evaluation of any open-vocabulary detector on "basketball" or "basketball rim/hoop" in broadcast frames. The best basketball pipelines from 2025 (Roboflow's) use a fine-tuned detector for ball and rim, not a zero-shot one. Treat open-vocabulary models and SAM2 as label accelerators inside a human-reviewed loop on in-domain frames, not as the detector. Grounding DINO, OWLv2, Florence-2 and SAM2 are permissively licensed (Apache-2.0/MIT), and YOLO-World is GPL-3.0, so all of these can be used with an AGPL-3.0 project. SAM3 uses a custom "SAM License" with field-of-use restrictions, so keep it as an offline labelling tool at most.

### Cited Findings

**Licences and sizes (Hugging Face model cards / repos)**
- Grounding DINO tiny (`IDEA-Research/grounding-dino-tiny`): Apache-2.0, 172.3M params, loads with `AutoModelForZeroShotObjectDetection` in transformers. — [HF card](https://hf.co/IDEA-Research/grounding-dino-tiny)
- OWLv2 base (`google/owlv2-base-patch16-ensemble`): Apache-2.0, 155.0M params, zero-shot object detection in transformers. — [HF card](https://hf.co/google/owlv2-base-patch16-ensemble)
- Florence-2-large: MIT licence, 776.7M params. — [HF card](https://hf.co/microsoft/Florence-2-large)
- SAM 2.1: checkpoints, demo and training code are Apache-2.0. Sizes and speeds on an A100 (torch 2.5.1, CUDA 12.4): tiny 38.9M / 91.2 FPS, small 46M / 84.8 FPS, base+ 80.8M / 64.1 FPS, large 224.4M / 39.5 FPS. `vos_optimized=True` compiles the whole video predictor for a "major VOS speedup". The example code uses `torch.autocast(..., dtype=torch.bfloat16)`. — [facebookresearch/sam2](https://github.com/facebookresearch/sam2); [HF sam2.1-hiera-large (Apache-2.0)](https://hf.co/facebook/sam2.1-hiera-large)
- SAM 3: 848M params per the repo (the HF metadata says 859.9M, likely including the video components). The checkpoints are gated on HF (request access, then `hf auth login`). It needs Python 3.12+, PyTorch 2.7+ and CUDA 12.6+. Given a short text phrase, it can "exhaustively segment all instances of an open-vocabulary concept", and in video it adds the text prompt on one frame, then propagates. SAM 3.1 ("Object Multiplex", faster multi-object tracking) was released on 2026-03-27 as `facebook/sam3.1`. — [facebookresearch/sam3](https://github.com/facebookresearch/sam3); [HF facebook/sam3 (license: other, gated)](https://hf.co/facebook/sam3); [paper arXiv 2511.16719](https://arxiv.org/abs/2511.16719)
- SAM License (updated 2025-11-19):
  - Grants a "non-exclusive, worldwide, non-transferable and royalty-free limited license" to use, reproduce, distribute and modify. Commercial use is not excluded.
  - Redistribution must include a copy of the Agreement.
  - It forbids ITAR-regulated use and "military or warfare purposes, nuclear industries or applications, espionage".
  - Meta may modify the terms, and continued use counts as acceptance. Licences terminate on breach or if you bring patent litigation against Meta.
  - It is not presented as an OSI open-source licence. — [SAM3 LICENSE](https://github.com/facebookresearch/sam3/blob/main/LICENSE)
- YOLO-World: the code is GPL-3.0 ("supported for commercial usage"), and the README states no separate weights licence. LVIS AP for V2.1 is S 18.5 / M 24.1 / L 26.8 / X 28.6 at 640 px, and L reaches 28.7 at 1280. It supports normal fine-tuning, prompt tuning and reparameterized fine-tuning, plus ONNX export (TensorRT is "coming soon"). CVPR 2024. — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World); [arXiv 2401.17270](https://arxiv.org/abs/2401.17270)
- Licence compatibility: GPLv3 section 13 explicitly allows combining a GPLv3 work with an AGPLv3 work. — [GNU GPLv3 §13](https://www.gnu.org/licenses/gpl-3.0.html)
- The FSF lists Apache-2.0 as compatible with GPLv3. — [GNU licence list](https://www.gnu.org/licenses/license-list.html#apache2)

**Zero-shot quality evidence (general, not basketball-specific)**
- Grounding DINO (Swin-L) set a zero-shot record on the ODinW benchmark at 26.1 AP when published. — [Grounding DINO paper, arXiv 2303.05499](https://arxiv.org/pdf/2303.05499)
- A third-party LVIS zero-shot leaderboard ranks Grounding DINO 1.5 Pro first (47.6 AP), OWLv2 ViT-L second (44.6) and YOLO-World v2-X third (35.4). — [CodeSOTA](https://codesota.com/tasks/zero-shot-object-detection)
  - Conflict: the YOLO-World README reports 28.6 AP for V2.1-X at 640 px. [YOLO-World README](https://github.com/AILab-CVC/YOLO-World)
  - Grounding DINO 1.5 Pro is not an open-weights model in that listing's sense, so check the listing against the original papers.
- I found no zero-shot benchmark of Grounding DINO, OWLv2 or YOLO-World on basketball hoop or rim detection. The basketball hoop/rim work I found is all supervised:
  - BGS-YOLO (YOLOv8-based ball detector, PLOS ONE 2025). — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12380336/)
  - A Kaunas University of Technology study that trained YOLOv5/v7/v9 for backboard, rim, net and shooting box, where YOLOv9-C did best. — [CEUR-WS Vol-3885 paper26](https://ceur-ws.org/Vol-3885/paper26.pdf)
  - A scoring-detection paper that notes small-object hoop detection is a weak spot. — [BEEI](https://beei.org/index.php/EEI/article/download/11374/4955)
  - These come from search snippets; I did not fully read the papers.

**Closest open precedent: Roboflow's 2025 basketball pipeline**
- It uses a fine-tuned RF-DETR-S (not zero-shot) on Roboflow Universe `basketball-player-detection-3-ycjdo`. The dataset has 10 classes: ball, ball-in-basket, number, player, player-in-possession, player-jump-shot, player-layup-dunk, player-shot-block, referee, rim. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players); [dataset](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)
- The full pipeline runs "roughly 1 to 2 FPS on a T4", and SAM2 tracking is "the biggest source of slowdown". RF-DETR is Apache-2.0. Made-basket logic is deferred to a separate tutorial. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players); [Colab notebook](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/basketball-ai-how-to-detect-track-and-identify-basketball-players.ipynb)
- In the same pipeline, jersey-number labels were auto-annotated with SmolVLM2 and then manually refined. SmolVLM2 accuracy went from 56% out of the box to 86% after fine-tuning, and a ResNet classifier reached 93%. Auto-label, human refine, fine-tune beat zero-shot by a large margin there. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)

**Auto-label tooling and human review**
- autodistill:
  - The core is Apache-2.0, but "each Base or Target model plugin may use its own license".
  - Base models include GroundingDINO, Grounded SAM 2, OWLv2, OWL-ViT, DETIC and others. Target detectors include YOLOv8, YOLO-NAS, YOLOv5 and DETR.
  - The workflow is ontology, `base_model.label(folder)`, then `target.train(data.yaml)`.
  - It runs with "no human intervention in between". Human-in-the-loop is only on the roadmap.
  - Stated limits: base models are "not perfect yet" and "large, slow, and expensive", and target models "don't generalize well beyond the information described in their Dataset". — [autodistill README](https://github.com/autodistill/autodistill)
- CVAT's SAM 2 video tracker is an Enterprise feature that customers can self-host, and a GPU is recommended. A newer "AI Tracker: SAM2" runs as user-side agent auto-annotation functions, but only for CVAT Online and Enterprise. — [CVAT docs, Enterprise SAM2 tracker](https://docs.cvat.ai/docs/enterprise/segment-anything-2-tracker); [CVAT docs, AI agent SAM2 tracker](https://docs.cvat.ai/docs/annotation/auto-annotation/segment-anything-2-tracker/); [CVAT blog](https://www.cvat.ai/resources/blog/sam2-ai-agent-tracking)
- SAMannot (2026) is an open-source, local, memory-efficient SAM2 human-in-the-loop video annotation tool. Its authors position it as complementing CVAT's open-source edition, which "lacks efficient tracking". — [arXiv 2601.11301](https://arxiv.org/html/2601.11301)
- SAM 3 speed, all on large GPUs: 30 ms per image with 100+ objects on an H200, and "near real-time for ~5 concurrent objects" for video. — [Ultralytics SAM 3 docs](https://docs.ultralytics.com/models/sam-3)
- SAM 3.1 runs about 32 fps against SAM 3's ~16 fps on an H100 for medium object counts. — [Labellerr, third-party](https://www.labellerr.com/blog/sam-3-vs-sam-3-1-performance-comparison/)
- A Colab SAM3 tutorial used an A100 "for a faster experience". — [DataCamp](https://www.datacamp.com/tutorial/sam3-tutorial-segment-everything-3-build-a-privacy-filter)
- I found no T4 benchmark for SAM3.

**Dataset size and quality guidance**
- Ultralytics recommends:
  - "≥ 1500 images per class" and "≥ 10000 instances (labeled objects) per class".
  - Images that "must be representative of deployed environment".
  - "All instances of all classes in all images must be labeled. Partial labeling will not work."
  - "about 0-10% background images to help reduce FPs".
  - Pretrained weights for small to medium datasets, starting at about 300 epochs. — [Ultralytics training tips](https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/)

### Inferences
- **Why the current fix failed.** Upscaled hoop crops recovered nothing, so the failure is appearance shift, not object size:
  - A low stands camera sees the rim nearly edge-on, with the net and backboard from below and crowd behind.
  - The ball, lighting and background differ from NBA broadcasts.
  - Tiling or SAHI-style zoom will not fix this. In-domain labels will. This matches Ultralytics' "representative of deployed environment" rule.
- **Recommended loop.** Effort is about 1-2 days, and the whole loop runs on a free T4.
  1. **Sample frames.** Take them from this broadcast, weighted toward shot windows: the ~5 s before each score change (see Q2) plus random play frames. A start of ~500-1,500 frames is enough to fine-tune from the existing NBA weights.
     - The user's own 14 made field goals × 5 s × 25-30 fps ≈ 1,750-2,100 frames already. Subsample every 2nd-3rd frame, because adjacent frames are highly correlated.
     - Add 0-10% pure-background frames, such as crowd and replays.
  2. **Pre-label the rim.** Run Grounding DINO-tiny or OWLv2 (both Apache-2.0) with prompts such as "basketball hoop" and "basketball rim with net", at ~1-2 sampled fps.
     - Better: click the rim once per camera shot and propagate it with SAM2-tiny/small (Apache-2.0). The rim is a static world object, so propagation is very reliable within a shot.
  3. **Pre-label the ball.** Use the existing YOLO11s plus an open-vocabulary detector ("basketball", "orange ball").
     - For the hard near-rim frames, place one box at shot release and let SAM2 propagate through the flight. Convert masks to boxes.
     - Keep only detections that form temporally consistent tracks: at least 3 consecutive frames inside a gating radius, with a smooth or parabolic path.
  4. **Review by hand.** Correct boxes in a free tool, for example CVAT open-source as plain review of imported pre-annotations, SAMannot, or Label Studio.
     - Free CVAT does not give you the SAM2 tracker, so run SAM2 in Colab and import its output.
     - Label every ball, rim and ball-in-basket instance in each kept frame, because partial labels break training.
  5. **Fine-tune and repeat.** Fine-tune YOLO11s (AGPL-3.0, consistent with the project) starting from the NBA weights, with NBA plus new-domain frames mixed. Iterate once or twice: mine frames where the new model has low confidence or where tracks break near the rim, then label those.
- **Label definition tip.** Consider labelling a larger "hoop" box (rim plus net) in this domain. From a low angle the rim is a thin sliver. The rim-height and rim-span tests can use the top edge of the hoop box.
- **Expected gain.** No published number exists for this exact shift. Recovering the rim should be near-total, because it is static and easy to label. Ball-near-rim recall should improve substantially. This is an estimate, not a measurement.
- **Compute.**
  - Labelling with Grounding DINO-tiny or OWLv2 at 1-2 fps on a T4 takes minutes per game.
  - SAM2-tiny/small propagation over a few thousand frames takes minutes. A T4 is several times slower than an A100, so expect roughly 15-30 FPS for tiny. This is an estimate.
  - T4 (Turing) lacks native bf16, so switch SAM2's `bfloat16` autocast to fp16 or fp32.
  - YOLO11s fine-tuning on about 1-2k images takes tens of minutes to a couple of hours on a T4. This is an estimate.
- **Model choices.**
  - **SAM3** ("basketball" text prompt across video) is the most automatic labeller, but it is gated and custom-licensed with use restrictions. Use it only offline, never bundled or redistributed with the AGPL code. It is also heavy for a T4 (848M params, no T4 benchmark).
  - **YOLO-World** (GPL-3.0) is AGPL-compatible and fast, but its LVIS AP is lower than OWLv2 or Grounding DINO. It is most useful as a fast prompt-tuned target, not as a labeller.
  - **Florence-2** (MIT) can be used, but at 777M params the large model is slow on a T4.

### Gaps
- There is no published zero-shot precision or recall for Grounding DINO, OWLv2, YOLO-World, Florence-2 or SAM3 on "basketball" or "rim/hoop" in broadcast or low-angle footage. Measure on about 100 labelled frames before committing.
- There are no published T4 runtimes for Grounding DINO, OWLv2, Florence-2 or SAM3 (only A100/H100/H200 figures).
- No source gives recommended confidence thresholds for auto-accept versus review. Pick them from a small precision-recall check.
- I did not verify:
  - The licence and size of the user's `basketball-player-detection-3` Roboflow Universe dataset (the Universe page returned 403).
  - Whether the SAM License restricts outputs (labels) produced with SAM3.
  - Label Studio's current SAM integrations and licence.

## Q2. Weak supervision from the broadcast itself: score-bug OCR, shot clock, play-by-play alignment

### Takeaway
Reading the on-screen score bug is an old, proven way to timestamp baskets.
- It goes back to Bettadapura et al. (ACM MM 2016), who OCR'd the NCAA graphics overlay.
- It appears in patents on scoreboard-change chaptering.
- A 2026 Lund thesis triggers basketball analysis on a score change and looks at the 10 s before it.

Recent NBA datasets (BasketEvent 2026, NSVA 2022) instead align official play-by-play using NBA-specific resources (the NBA API game clock, and NBA.com per-event clips). Those resources will not exist for an Indian junior championship. If this broadcast has a score bug, +2/+3 score changes are a nearly free, high-precision timestamp for made field goals. They serve as ground truth for evaluation, as a miner of frames to label, and even as a direct made-basket detector. I found no precedent for using the physical shot clock above the backboard.

### Cited Findings
- **Bettadapura, Pantofaru, Essa, ACM MM 2016**, "Leveraging Contextual Cues for Generating Basketball Highlights": 25 NCAA games with play-by-play stats. — [arXiv 1606.08955](https://arxiv.org/abs/1606.08955)
  - Per search-engine extracts of the full text, they OCR the graphics overlay (home score, visitor score, period, game clock) on each frame (Tesseract) and store it with the video timestamp. For example, "the home team score changed from '35' to '38'" locates a basket. — [PDF](https://arxiv.org/pdf/1606.08955)
  - I could not open the PDF text to verify engine details.
- **Patents.** US 8,606,090 ("Sport program chaptering") records the time of each scoreboard change and "exactly what changed, and the to/from values" as chapter points. — [USPTO PDF](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8606090)
  - US 11,792,441 B2 covers scoreboard text-region detection, noting that score and time "remain the same across at least some of the frames", which helps localise the board. — [Google Patents](https://patents.google.com/patent/US11792441)
- **Detect-then-OCR summarisation.** A YOLO-based sports summarisation paper detects the scoreboard with YOLO, OCRs the crop, and flags an event when the score changes by a preset delta, sampling about 1 frame/s. This is search-snippet level. — [ELCVIA v20 n1 (Guntuboina et al.)](https://elcvia.cvc.uab.cat/article/download/v20-n1-guntuboina/589/4064); see also [OCR-based scorecard summaries (CORE)](https://core.ac.uk/works/158007679)
- **Tesseract limits.** A tennis-scoring paper notes that plain Tesseract struggles on textured or shaded score-bug backgrounds and needs preprocessing. — [arXiv 1801.01430 (IIIT Hyderabad)](https://ar5iv.labs.arxiv.org/html/1801.01430)
- **Bian & Zhou, Lund University master's thesis (2026)**, "Towards Autonomous Sports Production: A Multimodal Pipeline for Multi-Angle Basketball Highlight Generation". — [LUP record](https://lup.lub.lu.se/student-papers/record/9236679)
  - It "watches the scoreboard" and runs deep video analysis only when a point change is detected, focusing on the 10-second window before the basket.
  - It reports 81.82% agreement with expert directors on camera-angle selection, and produces a highlight in about 20 s on a laptop.
  - The record does not name the OCR method and gives no precision or recall for score-change detection.
- **BasketEvent** (Zhang, Rao, Wu, Xie; arXiv 2607.21267, July 2026). — [arXiv abs](https://arxiv.org/abs/2607.21267); [HTML](https://arxiv.org/html/2607.21267v1)
  - Play-by-play comes from the NBA API, and "the game ID and game clock" are the temporal anchors for cutting event-centred broadcast clips. The paper does not describe OCR or report alignment error.
  - Size: 226 games, 34,931 videos (~90.6 h), 51,663 player-level samples. Ten categories include Made Shot and Missed Shot. There is a 1,000-sample manually timed subset (100 per class).
  - PlayNet (TimeSformer K-400 backbone, SAM3 tracking, Qwen2.5-VL identity) reaches F1 0.682, against SlowFast 0.456, R3D 0.412 and TimeSformer 0.329. This is macro over classes; no made/missed breakdown is given.
  - Data and code "will be made publicly available". No dataset licence is stated; the CC BY 4.0 on arXiv covers the paper.
- **BasketballBench** (arXiv 2608.23435) builds 2,501 possession-level clips and 7,980 QA pairs over 10 tasks on BasketEvent's test split. — [arXiv 2608.23435](https://arxiv.org/pdf/2608.23435)
- **PL-NBA** (arXiv 2608.19646) is a possession-level NBA video dataset with sub-events (dribbles, passes, shots, layups, dunks, free throws, etc.) labelled with outcomes such as made, missed or fouled. It includes about 1,000 made three-pointers.
  - **Licence: CC BY-NC 4.0, non-commercial, academic/research use only. Flag for any commercial use.** — [arXiv 2608.19646](https://arxiv.org/pdf/2608.19646)
- **NSVA** (Wu et al., ECCV 2022) scrapes NBA.com play-by-play together with the per-event video clips NBA.com publishes. It does not OCR.
  - Size: 132 games (2018-19), 32,019 clips, 84.8 h. Fine-grained labels include made and missed shot types.
  - Ball and basket are found with a YOLOv5 fine-tuned on 1,000 annotated frames.
  - No licence is stated. — [ar5iv 2208.04897](https://ar5iv.labs.arxiv.org/html/2208.04897); [code](https://github.com/jackwu502/NSVA)
- **"NBA Games"** collection: 189 full-length NBA game videos from YouTube, linked to NBA.com box scores and play-by-play. The licence and copyright status of the videos is unclear. — [NBA Games](https://choucisan.github.io/collections/nba_games/)

### Inferences
- **Fastest win (hours, CPU-only).** If the broadcast has a score bug:
  1. Crop its fixed region of interest and read the two team scores at 1-2 fps.
  2. Use per-digit template matching on the broadcaster's fixed font, or a small digit classifier; both are more robust than generic Tesseract on graphics. Alternatively use any permissively licensed OCR.
  3. Debounce: require the same reading for N consecutive samples.
  4. Emit made-FG events on +2/+3 deltas and free throws on +1. Reject decreases, which are corrections, and frames where the bug is missing (replays, ads).
- **Uses for these events.**
  1. Exact ground truth to evaluate the vision pipeline.
  2. A miner that pulls the T−10 s…T window before every score change into the labelling queue. These are exactly the frames where the detector fails today.
  3. A direct made-basket signal. Vision then only has to find the shooter and release time (the existing shooting-pose backdating) inside the window.
  - Missed shots still need vision.
- **Watch out for operator latency.** The scorer updates the bug some seconds after the ball goes through the net. Calibrate the lag on the 14 known made field goals. The Lund 10 s window is a reasonable default.
- **Play-by-play.** If FIBA LiveStats or BFI play-by-play exists for this event, align it via the game clock OCR'd from the score bug, the same game-clock-anchor idea as BasketEvent and Bettadapura. It gives shooter, shot type and made/missed for every attempt, which would also label missed shots.
- **NBA-derived datasets.** PL-NBA, BasketEvent and NSVA are NBA broadcast data from a different camera domain. They suit pretraining made/missed clip classifiers, but PL-NBA's NC licence and the unknown licences of the others make them risky for an AGPL deliverable that might be used commercially.
- **Shot clock above the backboard.** From a low stands camera its LED digits are tiny, and resets happen on many events (rebounds, turnovers, fouls). At best it corroborates the score bug. It is not a reliable primary timestamp.

### Gaps
- I do not know whether this Indian junior-championship stream has a score bug at all, or how stable it is through replays and ads. Check the video first.
- No precedent found for OCR of the physical shot clock above the backboard.
- No published accuracy for score-bug OCR (precision/recall, latency) in basketball. The Lund record gives none.
- I did not verify whether public play-by-play (FIBA LiveStats) exists for Indian junior national championships.
- I did not verify current licences of specific OCR engines (Tesseract, PaddleOCR, EasyOCR) in this session.
- BasketEvent's data and licence are not yet released.

## Q3. Temporal ball models for basketball with moving cameras (WASB-SBDT, TrackNetV3/V4/V5, BlurBall)

### Takeaway
WASB-SBDT is the only one of these with published basketball results, and its basketball data comes from a moving, zooming NBA camera:
- F1 82.6 / AP 77.1 at Step=1, and 80.6 / 71.5 at Step=3.
- Tiny model: 1.5M params, input 288×512, 3 stacked frames.
- MIT licence.

It has two caveats. Training code is still "TBA", since only evaluation code and weights are released. Its basketball weights are NBA-domain, so they likely need in-domain fine-tuning too. TrackNetV3 has MIT-licensed training code and beats YOLOv7 by about 30 F1 points on shuttlecocks. TrackNetV3, TrackNetV4, TrackNetV5 and BlurBall have no basketball results, and they rely on background or frame-difference cues that assume a mostly static camera.

### Cited Findings
- **WASB (Tarashima et al., BMVC 2023)**, basketball set. — [arXiv HTML 2311.05237v1](https://arxiv.org/html/2311.05237v1); [arXiv abs](https://arxiv.org/abs/2311.05237)
  - Clips adapted from Yan et al. (2020), with 81 of 181 games annotated. Mostly 1920×1080.
  - The camera "frequently moves and zooms in rapidly".
  - Train: 70 games / 3,392 clips / 244,224 frames. Test: 11 games / 432 clips / 31,104 frames. That is 72 frames per clip, derived from the counts.
- **WASB basketball results** (τ = 4 px; F1 / Acc / AP / FPS). — [arXiv HTML 2311.05237v1](https://arxiv.org/html/2311.05237v1)

| Method | Params | F1 | Acc | AP | FPS |
|---|---|---|---|---|---|
| WASB, Step=1 | 1.5M | 82.6 | 73.4 | 77.1 | 22.3 |
| WASB, Step=3 | 1.5M | 80.6 | 71.3 | 71.5 | 30.2 |
| MonoTrack | 2.9M | 80.8 | 71.3 | 65.3 | 32.1 |
| TrackNetV2 | 11.3M | 78.8 | 69.3 | 64.6 | 28.0 |
| ResTrackNetV2 | 1.2M | 77.9 | 68.2 | 66.0 | 38.2 |
| DeepBall-Large | 1.0M | 57.2 | 47.5 | 36.6 | 30.9 |
| BallSeg | 12.7M | 16.8 | 20.5 | 5.3 | 29.5 |

- **WASB design.**
  - Input is resized to 288×512, and 3 consecutive frames are concatenated, producing 3 heatmaps.
  - Training: from scratch, Adam, 30 epochs, batch 8, hard-sample mining from epoch 20. Training time is not reported.
  - Experiments ran on a 4×V100 server; the FPS device is not stated.
  - Online tracking uses a local motion model with acceleration plus distance gating, explicitly not Kalman, and has no explicit camera-motion compensation.
  - At most one ball per frame.
  - Failure example in basketball: a false negative "because the ball is blurry and ambiguous". — [arXiv HTML 2311.05237v1](https://arxiv.org/html/2311.05237v1)
- **WASB repo.**
  - MIT licence. Tested with Python 3.8 and CUDA 11.3 on Ubuntu 18.04 with 4 V100s.
  - Training is "TBA"; only evaluation of pretrained models is documented, and there are no instructions for custom-video inference.
  - Basketball weights are `wasb_basketball_best.pth.tar` (also monotrack, restracknetv2, tracknetv2, etc.) via `setup_weights.sh`.
  - The basketball data (`NBA_data`) is downloaded from the SAM project page of Yan et al. — [WASB-SBDT](https://github.com/nttcom/WASB-SBDT); [GET_STARTED.md](https://github.com/nttcom/WASB-SBDT/blob/main/GET_STARTED.md)
  - That NBA data page currently returns 404, and no data licence or terms were found. — [ruiyan1995.github.io/SAM.html](https://ruiyan1995.github.io/SAM.html)
- **TrackNetV3** (ACM MM Asia 2023, badminton). — [qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3); [ACM DL](https://dl.acm.org/doi/10.1145/3595916.3626370)
  - MIT licence for code and checkpoints.
  - Adds background estimation as an auxiliary input, mixup, and trajectory rectification (inpainting of occluded segments). Sequences are 8 frames for tracking and 16 for rectification. Training code is included (`train.py`).
  - Test results: TrackNetV3 accuracy 97.51%, F1 98.56%, 25.11 FPS. TrackNetV2 F1 97.03%, 27.70 FPS. **YOLOv7 F1 68.00%**, 34.77 FPS.
- **TrackNetV4** (Raj, Wang, Gedeon, Sept 2024) adds motion attention maps from frame differencing. It was tested on tennis-ball and shuttlecock data only. — [arXiv 2409.14543](https://arxiv.org/abs/2409.14543v1)
- **TrackNetV5** (arXiv 2512.02789) argues that V4's absolute frame differences discard motion direction, and reports F1 0.9859 on the TrackNetV2 (badminton) dataset. — [arXiv 2512.02789](https://arxiv.org/pdf/2512.02789v3)
- **BlurBall** (table tennis, arXiv 2509.18387) labels the ball at the centre of the motion-blur streak and estimates blur jointly. It reports about 96.5 F1 in its 1-step setting, and recommends midpoint labelling for fast sports with motion blur. — [arXiv 2509.18387](https://arxiv.org/pdf/2509.18387)

### Inferences
- **Expected gain.** On the same footage, temporal heatmap models clearly beat single-frame detectors for small, blurred balls:
  - TrackNetV3 vs YOLOv7 on shuttlecocks: 98.6 vs 68.0 F1.
  - WASB vs single-frame DeepBall-Large on NBA basketball: 82.6 vs 57.2 F1.
  - So a temporal model is the right second step after in-domain labels. It will not fix appearance shift by itself: WASB's basketball weights are NBA-domain, the same shift that broke YOLO11s.
- **Practical path for WASB (about 2-4 days).**
  1. Evaluate WASB basketball weights zero-shot on the 14 made-FG windows. This takes under an hour, since inference is 1.5M params at 288×512 and fine on a T4.
  2. Then fine-tune on in-domain point labels: ball centre per frame, with the blur-centre convention from BlurBall. Use frames from Q1/Q2 mining, for example 30-60 clips of about 72 frames.
  3. Training code is TBA, so a short training loop must be written around the repo's model and quality-focal-loss components.
  - Labelling is cheap: one click per frame, or SAM2 propagation, then take centroids.
- **Moving-camera caution.** TrackNetV3's background estimation and TrackNetV4's frame-difference attention assume a mostly static background, and they degrade when a broadcast camera pans or zooms. WASB was the only one validated on a moving basketball camera.
  - If the low stands camera is fixed during half-court play, TrackNetV3 (MIT, training code available) is a viable alternative.
- **Licence and compute.**
  - WASB (MIT) and TrackNetV3 (MIT) are AGPL-compatible.
  - The NBA training data's terms are unknown. If the deliverable must be clean, ship weights fine-tuned only on your own labelled frames, or document the provenance.
  - Neither model has published T4 FPS. At 1-11M params and 288×512 they should run well within T4 limits; the 22-30 FPS reported on V100-class hardware suggests roughly near real time on a T4. This is an estimate.

### Gaps
- No published basketball F1 for TrackNetV3, TrackNetV4, TrackNetV5 or BlurBall.
- No T4 FPS for any of these models.
- WASB training-time and fine-tuning recipes are unpublished.
- The NBA data licence and terms are unknown (page 404).
- I did not verify licences for TrackNetV4, TrackNetV5 and BlurBall code.

## Q4. Court keypoints and homography to get the rim location from geometry when the rim detector fails

### Takeaway
Two open court-keypoint options exist:
- Roboflow's `basketball-court-detection-2`, with 33 landmarks and an RF-DETR keypoint model (Apache-2.0); the tutorial says "a Colab T4 is sufficient".
- `koppolusameer/yolo11n-basketball-court-keypoints`, a 48-slot skeleton under AGPL-3.0, so licence-aligned.

Neither publishes metrics, and neither documents rim or backboard keypoints. Both target NBA-style broadcast views. A floor homography alone cannot place the rim, which sits 3.05 m above the floor. You need full camera calibration or a vertical cue, and a low, oblique stands camera makes the homography poorly conditioned. For a single-venue tournament, it is cheaper to exploit the fact that the rim is static.

### Cited Findings
- **Roboflow RF-DETR keypoint tutorial.** — [Roboflow blog](https://roboflow.com/blog/train-rf-detr-keypoint); [dataset](https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2); [Colab](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/rf-detr-keypoint-detection.ipynb)
  - Dataset `basketball-court-detection-2` (v19) "provides 33 landmarks mapped to specific locations on a basketball court", such as lane corners and line intersections.
  - Training: `RFDETRKeypointPreview`, 50 epochs, batch 2, grad-accumulation 2, lr 1e-4, resolution 576. "A Colab T4 is sufficient for this tutorial."
  - No numeric accuracy is given; the metric is `val/keypoint_map_50_95`.
  - The keypoints build a homography to a 2D tactical board. RF-DETR is Apache-2.0.
- **koppolusameer/yolo11n-basketball-court-keypoints.** — [HF card](https://hf.co/koppolusameer/yolo11n-basketball-court-keypoints)
  - YOLO11n-pose, AGPL-3.0, 48 keypoints, fine-tuned on HF dataset `koppolusameer/basketball-keypoint-detection-yolov8`, "in broadcast frames".
  - No metrics or speed.
  - "Converting to court coordinates (homography) is a separate downstream step requiring an index->court-location map", which is not included.
- **Hoop geometry for back-projection.**
  - Rim height is 3.05 m (10 ft); one source gives ±6 mm. — [Dunkest](https://www.dunkest.com/en/nba/news/58065/rim-height-and-court-dimensions); [hometosight](https://hometosight.com/?p=27114)
  - Inner ring diameter is 45.72 cm. — [hometosight](https://hometosight.com/?p=27114)
  - Backboard is 1.80 × 1.05 m, set 1.2 m from the end line. — [Basketball England NBL facility standards](https://www.basketballengland.co.uk/media/13797/nbl-facility-standards.pdf)
  - The authoritative source is FIBA's 2026 equipment rules, valid from 1 Oct 2026; I did not verify the backboard setback in FIBA's own text. — [FIBA Official Rules 2026, Basketball Equipment](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2026-equipment-v1-0.pdf)

### Inferences
- **Back-projecting the rim (2-4 days, fragile).** A floor homography H maps only z=0 points. To project the rim centre (x_r, y_r, 3.05 m), first recover a full camera matrix:
  1. Assume square pixels and a principal point at the image centre.
  2. Solve the focal length from H's orthogonality constraints.
  3. Set r3 = r1 × r2, giving P = K[r1 r2 r3 t].
  4. Project the rim point.
  - Errors in H blow up with height and with grazing view angles, and both keypoint models were trained on high NBA views, so they will also suffer the low-camera domain shift. Expect to label in-domain court keypoints too.
- **Cheaper, robust alternative (hours).** The rim is fixed in the world:
  1. Take the median of all confident rim detections within a camera-steady segment.
  2. Hold that box through dropouts.
  3. If the camera pans or zooms, update the box by the frame-to-frame global motion estimated on background features (ORB+RANSAC homography or ECC in OpenCV).
  4. If the stream uses one or two fixed framings per hoop, a manual click once per framing plus a template or SAM2 track is enough.
  - This turns 4-57% rim coverage into near-continuous coverage without training. It is an estimate; validate it on the 14 made field goals.
- **Bonus cue once the rim box is reliable.** Motion energy or optical flow in the net region just below the rim, after compensating camera motion, gives a ball-free "ball went through the net" signal. It is an untested idea, but cheap enough to try before training anything.

### Gaps
- No published accuracy (PCK/OKS mAP) for either court-keypoint model, and no evaluation on low or oblique stands cameras.
- Neither model documents backboard or rim (elevated) keypoints.
- The landmark index-to-court map for the HF model is not published.
- I found no open basketball single-view full-calibration tool with rim projection. Soccer has camera-calibration benchmarks, but I did not research them here.

## Q5. Learned shot and event spotting practical on a T4 (E2E-Spot, T-DEED, short-clip action recognition) and the labelling it needs

### Takeaway
E2E-Spot (BSD-3) and T-DEED (GPL-3.0, AGPL-compatible) are compact, end-to-end precise-event spotters. They use RegNetY-200MF/800MF on 224-px frames, need only a single frame index per event, and ship pretrained checkpoints, so they are T4-feasible. T-DEED beats E2E-Spot at tight tolerance (FineDiving δ=1: 71.48-73.23 vs 68.40 mAP). Neither has been shown on basketball made/missed. They still need ball or rim visibility in the pixels, so they complement in-domain detection rather than replace it. Heavy basketball event models such as BasketEvent's PlayNet (TimeSformer + SAM3 + Qwen2.5-VL, macro F1 0.682) are not T4-practical.

### Cited Findings
- **E2E-Spot** (Hong et al., ECCV 2022, "Spotting Temporally Precise, Fine-Grained Events in Video"). — [jhong93/spot](https://github.com/jhong93/spot); [checkpoints](https://github.com/jhong93/e2e-spot-models/)
  - BSD-3 licence.
  - Architecture flag `rny002_gsm` is RegNet-Y 200MF with GSM. Frames are pre-extracted at about 224 px height.
  - Labels are a JSON per video (`video`, `num_frames`, `fps`, `width`, `height`, `events:[{frame, label, comment}]`).
  - Dataset loaders: tennis, Figure Skating, FineDiving, FineGym, SoccerNet-v2 and SoccerNet-Ball. Pretrained models are released.
- **T-DEED** (Xarles, Escalera, Moeslund, Clapés; CVsports @ CVPR 2024). — [arXiv 2404.05392](https://arxiv.org/abs/2404.05392); [HTML v2](https://arxiv.org/html/2404.05392v2); [arturxe2/T-DEED](https://github.com/arturxe2/T-DEED)
  - Architecture: RegNetY-200MF/800MF with GSF, an encoder-decoder for temporal discriminability. Input 224×224, clip length L=100 frames ("plateauing at 100").
  - Results, mAP at δ=1: FS-Comp T-DEED-200MF 85.15 vs E2E-Spot-200MF 81.00; FS-Perf 86.79-88.17 vs 85.10; FineDiving 71.48 (200MF) / 73.23 (800MF) vs 68.40. At δ=2, T-DEED is lower on FS-Comp (91.70 vs 93.50).
  - Data scale: FigureSkating has 11 videos, 371 performances and 4 classes, with annotations on 0.23% of frames. FineDiving has 3,000 clips and 4 classes.
  - Repo: GPL-3.0 plus a separate "LICENSE E2E-Spot" file. Checkpoints on Google Drive. Loaders include SoccerNet-Ball and Tennis.
  - GPU, memory and training time are not stated.
- **BasketEvent PlayNet:** TimeSformer (K-400) backbone with SAM3 tracking and Qwen2.5-VL identity assignment. Trained 10 epochs (AdamW, lr 5e-5, batch 8). Macro F1 0.682 over 10 basketball event classes; GPU not reported. — [arXiv HTML 2607.21267v1](https://arxiv.org/html/2607.21267v1)
- **Roboflow** reports its RF-DETR detects jump-shot and layup classes and "classifies shot outcomes". The made-basket logic is in a separate tutorial that I did not read. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players); [Roboflow shot evaluator post](https://blog.roboflow.com/how-to-build-an-ai-basketball-shot-evaluator/)

### Inferences
- **T4 practicality.** RegNetY-200MF at 224 px is a few-million-parameter backbone. Training E2E-Spot or T-DEED on a few full games of 224-px frames should fit a 16 GB T4 with batch and clip length reduced, for example L=64 instead of 100. This is an estimate; there are no published T4 numbers.
- **Labelling needed.** One frame index per event. Two or three classes are enough:
  - `shot_release`
  - `ball_through_net` (made)
  - `rim_contact_or_miss`
  - Bootstrap made events from score-bug changes (Q2) and adjust them to the exact frame. Missed shots need a human pass, or play-by-play if it exists.
  - FigureSkating shows these models train from about 371 sequences with 0.23% of frames labelled. One or two games of this tournament (about 60-80 field-goal attempts each, a typical game value, not sourced) is a plausible pilot.
- **Better input.** Spot on hoop-centred crops (from Q4's persistent rim box) at 224 px rather than full frames. This puts the rim, net and ball at usable resolution and lets the spotter learn "net swish" without explicit ball detection. It is likely the highest-value learned component after Q1-Q2.
- **Licence.** E2E-Spot (BSD-3) and T-DEED (GPL-3.0) are both AGPL-compatible.

#### Overall ranked plan across all five questions (inference, cheapest first)
1. **Score-bug OCR made-FG events (Q2).** Hours, CPU-only. Use them as ground truth, a frame miner and a direct made-basket signal. This depends on the stream having a score bug.
2. **Rim persistence with camera-motion compensation (Q4).** Hours, no training. Fixes the 4-57% rim coverage.
3. **In-domain labels and fine-tune YOLO11s (Q1).** About 500-1,500 frames weighted to score-change windows, pre-labelled with Grounding DINO-tiny, OWLv2 or SAM2 (Apache-2.0) and reviewed by hand. About 1-2 days on a free T4.
4. **WASB temporal ball model (Q3).** Evaluate zero-shot, then fine-tune on point labels. About 2-4 days, mostly writing the missing training loop.
5. **T-DEED or E2E-Spot on hoop crops (Q5),** bootstrapped from score-bug events. About 3-5 days.

Skip:
- SAM3 inside the shipped pipeline (licence, T4 cost).
- PL-NBA in any commercial deliverable (CC BY-NC).
- Back-projecting the rim from floor homography unless steps 1-2 fail.

### Gaps
- No published made/missed basketball results for E2E-Spot or T-DEED, and no published T4 training time or VRAM for either.
- I did not read the Roboflow shot-evaluator tutorial or Roboflow's separate made-basket tutorial, so their logic and accuracy are unknown.
- I found no low-angle or amateur (non-NBA) basketball made/missed dataset with a permissive licence.
