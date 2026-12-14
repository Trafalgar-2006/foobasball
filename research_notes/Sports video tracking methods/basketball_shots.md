# Basketball shot-attempt detection and made/missed classification from broadcast video (open-source, 2024-2026)

Research date: 2026-11-13. Every claim carries a URL. Where a claim comes from reading source code, the code file is cited. Inferences are marked separately.

## Q1. Rule-based ball + rim trajectory methods (avishah3/AI-Basketball-Shot-Detection-Tracker): how they work, reported accuracy, what breaks on broadcast

### Takeaway
avishah3 uses a 2-class YOLOv8 detector (ball, hoop) plus hand-tuned geometric zones around the hoop box. A shot is counted when the ball passes "up zone → down zone". A make is decided by a 2-point line fit at rim height. It reports 95% make accuracy and 97% shot accuracy, but the README gives no evaluation protocol, and testing was on outdoor ground-level phone video with one ball and one hoop. Absolute-pixel thresholds and a hoop-jump filter make it fragile on panning, zooming broadcast footage. It also has no license.

### Cited Findings
**Pipeline and model**
- YOLOv8 (Ultralytics) plus OpenCV, with a pre-trained `best.pt`. The training data is a custom dataset referenced in `config.yaml`, not a named public dataset. — [README](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker)
- Two classes: `Basketball` and `Basketball Hoop`. — [shot_detector.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/shot_detector.py)

**Confidence thresholds**
- A ball point is kept if conf > 0.3, or if conf > 0.15 when the ball is inside the hoop region. — [shot_detector.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/shot_detector.py)
- A hoop point is kept only if conf > 0.5. — [shot_detector.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/shot_detector.py)
- The hoop region is hoop center x ± 1·w and from center y − 1·h to center y + 0.5·h. — [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)

**Shot (attempt) logic**
- `detect_up`: ball within hoop center x ± 4·hoop_w, and y between (center_y − 2·hoop_h) and (center_y − 0.5·hoop_h). — [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)
- `detect_down`: ball y > center_y + 0.5·hoop_h, with no x check. — [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)
- An attempt requires `up_frame < down_frame`. It is evaluated only when `frame_count % 10 == 0`, and the flags reset after each attempt. There is no explicit cooldown. — [shot_detector.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/shot_detector.py)

**Make logic (`score`)**
- Rim height is the top of the hoop box (center_y − 0.5·h).
- The function takes the last ball point above rim height and the next point after it, then runs `np.polyfit(x, y, 1)` on those two points only. It is not a regression over the full arc.
- It predicts x at rim height. That x must fall in center_x ± 0.4·hoop_w, widened by a fixed `hoop_rebound_zone = 10` pixels (absolute, not scaled).
- There is no guard for slope m = 0 (division by zero).
- Source for all of the above: [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)

**Cleaning filters**
- Ball: a point is dropped if it moves more than 4× the previous box diagonal within fewer than 5 frames. Points with aspect ratio > 1.4 are dropped. Points older than 30 frames are aged out. — [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)
- Hoop: a point is dropped if it moves more than 0.5× the box diagonal within fewer than 5 frames. Points with aspect ratio > 1.3 are dropped. At most 25 points are kept. — [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)

**Reported accuracy and stated limits**
- Reported accuracy: "Score Detection Accuracy: 95%" and "Shot Detection Accuracy: 97%". The README gives no test set or protocol. — [README](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker)
- Stated limits:
  - "will not work if multiple basketballs and hoops are in frame".
  - Tested on "input videos that were shot outdoors from a phone camera on the ground".
  - Performance depends on video quality, lighting, and ball/hoop visibility.
  - Source: [README](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker)

**Repo status**
- The GitHub API reports `"license": null`, 286 stars, and last push 2025-02-06. — [GitHub API](https://api.github.com/repos/avishah3/AI-Basketball-Shot-Detection-Tracker)

**Related ball-only trajectory evaluator (Roboflow, Aug 2026)**
- A tracker that relies on continuous ball visibility misjudges makes during brief gaps. In the author's test, "two shots that actually went in were recorded as misses because the camera lost sight of the ball right at the hoop". The net hid the ball for about 2 frames. — [Roboflow shot evaluator](https://roboflow.com/blog/how-to-build-an-ai-basketball-shot-evaluator)
- In 2D, a ball passing behind the rim looks like one going through the net. "Certain front-rim bounce-outs look identical to rattle-in makes from one pov." — [Roboflow shot evaluator](https://roboflow.com/blog/how-to-build-an-ai-basketball-shot-evaluator)

### Inferences
These are failure modes on broadcast video, derived from the code above.
- **Camera pans and zooms.** All zones are in absolute frame pixels, anchored to the latest accepted hoop box. The hoop filter discards hoop moves larger than 0.5× its diagonal within 5 frames, so on a fast pan the hoop anchor can lag. The ball trajectory then mixes camera motion with ball motion.
  - Fix: express ball positions relative to the per-frame rim box (rim-centered, rim-width-normalized coordinates).
- **Small broadcast rims.** On a wide broadcast shot the rim may be only tens of pixels wide. The fixed 10-pixel rebound tolerance then becomes a large fraction of rim width, which inflates false "makes". On close phone footage the same tolerance is negligible.
- **Rim occlusion and hand occlusion.**
  - `score()` needs a ball point above rim height and one immediately after.
  - A ball hidden by the net, backboard or defenders leaves only noisy bracketing points.
  - The conf > 0.15 relaxation near the hoop partly mitigates this.
  - Roboflow's evaluator saw the same failure (makes logged as misses).
- **Multiple rims.** Wide shots, or both baskets during transition, break the explicit single-hoop assumption.
- **Replays and cutaways.** The method has no notion of a scene cut. A replay of a make within the 30-frame ball history window could be double-counted.
- **Accuracy claims.** 95% / 97% should be treated as anecdotal (no protocol, phone video) and not as broadcast performance.
- **License.** With no license, the code is "all rights reserved" by default. Re-implement the idea rather than copy the code.

### Gaps
- No public evaluation of avishah3 on broadcast footage was found.
- The README does not describe how the 95% / 97% figures were measured.

## Q2. Detection-class-based methods (Roboflow basketball-player-detection-3, 2025 blog + notebooks): how Roboflow detects shots and makes

### Takeaway
Roboflow's "Make or Miss - Jumpshot Detection" notebook does not track the ball's trajectory. It uses a small per-frame state machine over three detector classes:
- `player-jump-shot` or `player-layup-dunk` for at least 3 consecutive frames starts a shot.
- `ball-in-basket` for at least 2 consecutive frames within 1.7 s means MADE.
- Otherwise the shot is marked MISSED at the deadline.

Because each frame is classified on its own, the logic tolerates camera pans and does not need hoop coordinates. It moves the hard part into detector quality on rare classes. A court-keypoint model maps shot locations onto a 2D court.

### Cited Findings
**Detector and dataset**
- Detector dataset: `basketball-player-detection-3-ycjdo`, with 10 classes: ball, ball-in-basket, number, player, player-in-possession, player-jump-shot, player-layup-dunk, player-shot-block, referee, rim. — [Roboflow blog, 30 Sep 2025](https://roboflow.com/blog/identify-basketball-players); [Universe page](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)
- The model is RF-DETR-S (Apache-2.0), chosen for its speed/accuracy balance and fine-tunable in Colab. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)
- The 2025 player blog did not implement shot detection; it deferred shots and makes to a separate tutorial. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)

**Notebook models, IDs and thresholds**
- Model IDs: `PLAYER_DETECTION_MODEL_ID = "basketball-player-detection-3-ycjdo/4"` and `COURT_DETECTION_MODEL_ID = "basketball-court-detection-2/14"`, loaded through Roboflow `inference-gpu` with an API key. — [make-or-miss notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- Detection thresholds: `CONFIDENCE_THRESHOLD = 0.3`, `IOU_THRESHOLD = 0.7`. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- Class IDs used: `BALL_IN_BASKET_CLASS_ID = 1`, `JUMP_SHOT_CLASS_ID = 5`, `LAYUP_DUNK_CLASS_ID = 6`. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- Per-frame booleans are simply "any detection of that class in the frame", e.g. `has_ball_in_basket = len(detections[detections.class_id == 1]) > 0`. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)

**State machine (`ShotEventTracker`)**
- Debounce constants: `JUMP_SHOT_MIN_CONSECUTIVE_FRAMES = 3`, `LAYUP_DUNK_MIN_CONSECUTIVE_FRAMES = 3`, `BALL_IN_BASKET_MIN_CONSECUTIVE_FRAMES = 2`. — [roboflow/sports tools.py (feat/basketball)](https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/tools.py)
- Timing, instantiated in the notebook:
  - `reset_time_frames = int(fps*1.7)` (make deadline)
  - `minimum_frames_between_starts = int(fps*0.5)`
  - `cooldown_frames_after_made = int(fps*0.5)`
  - Source: [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- Rules (all from [tools.py](https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/tools.py)):
  1. START fires when a consecutive counter equals its threshold.
  2. Starts are suppressed during the post-made cooldown.
  3. If a new start fires while a shot is in progress and at least `minimum_frames_between_starts` have elapsed, the old shot is closed as MISSED and a new one begins. Otherwise the new start is ignored.
  4. MADE fires when ball-in-basket reaches 2 consecutive frames.
  5. MISSED fires at the deadline.
  6. The ball-in-basket counter resets at each shot start.

**Court mapping and sample footage**
- Shot locations are mapped to a top-down court. The pipeline uses court keypoints (keypoint confidence > 0.5), `KeyPointsSmoother(length=3)`, a `ViewTransformer` homography and `draw_made_and_miss_on_court`. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- Sample inputs are short NBA broadcast clips named by game clock, e.g. `boston-celtics-new-york-knicks-game-1-q1-03.16-03.11.mp4`. This shows the method was demoed on broadcast footage. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- Dependencies are `inference-gpu`, `supervision`, and `sports` from the `feat/basketball` branch. The roboflow/sports repo is MIT, 5.5k stars. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb); [GitHub API](https://api.github.com/repos/roboflow/sports)

**Compute**
- The notebook metadata targets a Colab **L4** GPU, not a T4. — [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)
- The sister player-ID pipeline (RF-DETR + SAM2 + SigLIP + SmolVLM2/ResNet) runs at roughly 1-2 FPS on a T4 and is "not real-time". SAM2 is the bottleneck. — [Roboflow blog](https://roboflow.com/blog/identify-basketball-players)

**Independent check**
- A bachelor's thesis built a shot-counting proof of concept on two pretrained Roboflow models: one for jump shot, layup/dunk and ball-in-basket, and one for court keypoints. Per its listing, the made/missed decisions mostly matched human judgment. The full text returned HTTP 403, so the numbers are not verified. — [Theseus thesis](https://www.theseus.fi/handle/10024/909540)

### Inferences
**Strengths for broadcast**
- No ball trajectory, no hoop anchor and no camera-motion compensation are needed. Pans and zooms only matter insofar as they hurt per-frame detection.
- `ball-in-basket` is a direct visual "make" cue, so it sidesteps the 2D in-front-of-rim ambiguity that trajectory methods suffer from.

**Weaknesses**
- **Missed shot actions.** Recall depends on the action classes (`player-jump-shot`, `player-layup-dunk`) firing for 3 or more frames. Tip-ins, putbacks, floaters and heaves that don't look like a jump shot or layup may never START, so they become silent misses in the attempt count.
- **False makes.** Any false `ball-in-basket` for 2 frames within 1.7 s produces a false MADE.
- **Rim not used.** There is no geometric check that ball-in-basket overlaps the rim, even though `rim` is a class.
- **Replays.** The tracker resets only on deadline or new start, so replays can produce duplicate events.
- **Licensing and lock-in.** The weights are Roboflow-hosted (API key, `inference`). Model and dataset licensing should be checked on Universe before redistributing.

**T4 feasibility**
- The make-or-miss path uses only RF-DETR-S plus an optional court-keypoint model, with no SAM2. It should be much faster than the 1-2 FPS SAM2 pipeline on a T4.
- No measured T4 FPS was found for it (see Gaps).

### Gaps
- No precision or recall for shot START, MADE or MISSED is reported in the notebook or blog.
- The Universe dataset page returned HTTP 403, so the image count, split, license and per-class mAP of `basketball-player-detection-3-ycjdo` v4 could not be verified.
- No T4 FPS for the make-or-miss notebook was found.
- The thesis numbers are unverified (403).

## Q3. Learned temporal / action approaches (action recognition, event spotting, play-by-play-aligned datasets): practical on a T4?

### Takeaway
Clip-level classifiers trained on broadcast shot clips are feasible on a T4 at low resolution, but accuracy is modest and partly shortcut-driven. On Basketball-51, R(2+1)D-18 at 112×112×16 frames reaches 69.3% 8-way test accuracy. Large 2026 benchmarks (BasketEvent, PL-NBA) show made/missed recognition is still hard (F1 around 0.71-0.74), and they use heavy backbones and SAM3/VLM components. Event spotting (E2E-Spot) is the lightest learned option, but it needs frame-level labels you would make yourself.

### Cited Findings
**Basketball-51**
- Dataset: shooting clips from 51 broadcast NBA games in 8 classes. Clips keep scoreboards and a moving camera.
- Splits are by disjoint games: 7,750 train / 1,440 val / 1,121 test clips.
- Source: [Tian & Cohen, arXiv 2610.33263 (Oct 2026)](https://arxiv.org/html/2610.33263); original dataset paper [Basketball-51, CS & IT 2021](https://aircconline.com/csit/abstract/v11n7/csit110712.html)
- R(2+1)D-18 (Kinetics-400 pretrained), 112×112 input, 16 frames, batch 32:
  - 69.3% test accuracy.
  - 50.9% with random blur and 43.7% with central 60×60 blur.
  - Grad-CAM highlights the shooter and net, and sometimes the crowd. The authors could not rule out shortcut learning.
  - Source: [arXiv 2610.33263](https://arxiv.org/html/2610.33263)

**BasketEvent (Jul 2026)**
- About 35k broadcast clips, 90.6 h, 51k player-level events from 226 games. There are 10 classes, including Made Shot and Missed Shot.
- Labels come from NBA API play-by-play, aligned by game ID and game clock.
- Baselines (overall F1): R3D 0.412, SlowFast 0.456, TimeSformer 0.329, PlayNet 0.682. No per-class made/missed numbers are reported.
- The pipeline uses SAM3 tracking and Qwen2.5-VL for jersey ID. Data is "will be made publicly available", with no URL yet.
- Source: [arXiv 2607.21267](https://arxiv.org/html/2607.21267)

**PL-NBA (Aug 2026)**
- 60 NBA games (2022-2025), 11,000 possession-level clips, 1080p, 31,567 sub-events.
- Outcome classes include 3pt/2pt/layup/free-throw made/missed.
- Event recognition (ResNet-18 + motion module) gets 3ptShot.made F1 0.7117 and 3ptShot.missed F1 0.7362. TriDet+I3D temporal localization reaches avg AP 56.31 at tIoU 0.5.
- License is CC BY-NC 4.0 (academic/research only). Repo: [github.com/holhouse/PL-NBA-Dataset](https://github.com/holhouse/PL-NBA-Dataset). Compute is not reported.
- Source: [arXiv 2608.19646](https://arxiv.org/html/2608.19646v1)

**Other learned options**
- A follow-up paper builds made/missed shot tracks from BasketEvent and adds a six-way shot-zone classification task. Not read in full. — [arXiv 2608.23435](https://arxiv.org/html/2608.23435v1)
- E2E-Spot (ECCV 2022) is end-to-end, frame-precise event spotting from pixels:
  - Backbone example: RegNet-Y 200MF + GSM.
  - Frames resized to about 224 px high.
  - Supports custom datasets through JSON labels, with SoccerNet ball-action configs.
  - Code is BSD-3. GPU and training time are not stated.
  - Source: [jhong93/spot](https://github.com/jhong93/spot)
- A HuggingFace model `leharris3/VideoMAE-Small-NBA-Shot-Classification` surfaced in search, but the page returned HTTP 401 (gated or removed), so it is unverified. — [HF](https://huggingface.co/leharris3/VideoMAE-Small-NBA-Shot-Classification)

### Inferences
**T4 practicality**
- **Practical:** R(2+1)D-18 at 112 px × 16 frames, and E2E-Spot with RegNet-Y 200MF at about 224 px. Both are small and fit in 16 GB at modest batch sizes.
- **Impractical for a free-Colab project:** TimeSformer, VideoMAE-B and larger, SAM3 + Qwen2.5-VL pipelines (BasketEvent), and training TriDet+I3D features end to end. These are slow, memory-heavy, or depend on unreleased data.

**Accuracy vs rules**
- Learned clip classifiers (about 69% 8-way; made/missed F1 about 0.71-0.74) do not clearly beat a well-tuned detector + rule pipeline on made/missed. They also risk learning broadcast shortcuts such as crowd reaction or scoreboard changes.
- Their main value would be as a second-opinion classifier on short clips around a detected attempt.

**Play-by-play alignment**
- Weak labels from NBA play-by-play (BasketEvent-style, game-clock aligned) are the scalable route for evaluation and ground truth on broadcast footage. They could be used to measure the precision and recall of a rule-based pipeline without manual labeling.

### Gaps
- No measured T4 training or inference throughput was found for any basketball temporal model.
- No basketball-specific E2E-Spot or T-DEED checkpoint was found.
- BasketEvent data is not yet released.
- The Basketball-51 license and download location were not found.

## Q4. Datasets for training ball / rim / player detectors on broadcast basketball (license, size)

### Takeaway
For broadcast-style detection, the practical option is Roboflow Universe, chiefly `basketball-player-detection-3-ycjdo`, which has ball, rim and ball-in-basket plus action classes. Size and license could not be verified (403). Academic datasets are either not broadcast (DeepSportradar is a fixed camera array, non-commercial) or are video-level labels without boxes (Basketball-51, PL-NBA, BasketEvent).

### Cited Findings
**Detection datasets**

| Dataset | Content | Size | License | Source |
|---|---|---|---|---|
| `roboflow-jvuqo/basketball-player-detection-3-ycjdo` (v4 used in notebook) | 10 classes incl. ball, ball-in-basket, rim, player-jump-shot, player-layup-dunk | Not stated in blog; page 403 | Unverified | [Universe](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo), [blog](https://roboflow.com/blog/identify-basketball-players) |
| Roboflow jersey-number crops | Number crops from the 2025 NBA Playoffs | About 3.6k images | Not stated; no URL | [blog](https://roboflow.com/blog/identify-basketball-players) |
| `basketball-court-detection-2` (v14) | Court keypoints for homography | Not checked | Not checked | [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb) |
| University of Arizona "Basketball Shooting Robot" (forked) | People, shooting actions, ball, rim; only ball and rim used | About 9.8k images | Not checked | [shot evaluator](https://roboflow.com/blog/how-to-build-an-ai-basketball-shot-evaluator) |
| DeepSportradar-v1 | Ball 3D localization, calibration, instance segmentation, re-ID | Not checked | CC BY-NC-SA 4.0 per [Dataset Ninja](https://datasetninja.com/deep-sport-radar) (arXiv paper itself CC BY-NC-ND 4.0) | [arXiv 2208.08190](https://arxiv.org/abs/2208.08190), [code](https://github.com/gabriel-vanzandycke/deepsport) |

- The shot evaluator's RF-DETR-small on the Arizona dataset scored mAP50 88.84, P 75.7, R 84.9. It detected the ball in 98.1% of in-flight frames (759/774). — [shot evaluator](https://roboflow.com/blog/how-to-build-an-ai-basketball-shot-evaluator)
- DeepSportradar is recorded with the Keemotion/Synergy automated camera system, explicitly not broadcast footage. — [arXiv 2208.08190](https://arxiv.org/pdf/2208.08190.pdf)
- Other Universe shot datasets exist, but their size and license were not verified:
  - [sportsai-basketball/shot-detection-dataset](https://universe.roboflow.com/sportsai-basketball/shot-detection-dataset)
  - [baskettttttt/hoop-shot-detection](https://universe.roboflow.com/baskettttttt/hoop-shot-detection)
  - [dm-vision/bballshotdetectionv4b](https://universe.roboflow.com/dm-vision/bballshotdetectionv4b)
  - [amrita-hlhw6/basketball-and-hoop-detection](https://universe.roboflow.com/amrita-hlhw6/basketball-and-hoop-detection)
  - [jushoop/basketball-shot](https://universe.roboflow.com/jushoop/basketball-shot)

**Video-level (no boxes)**
- Basketball-51: about 10.3k clips, 51 games, 8 classes. — [arXiv 2610.33263](https://arxiv.org/html/2610.33263)
- PL-NBA: 11k clips, CC BY-NC 4.0, no bounding boxes. — [arXiv 2608.19646](https://arxiv.org/html/2608.19646v1)
- BasketEvent: about 35k clips, from play-by-play, unreleased. — [arXiv 2607.21267](https://arxiv.org/html/2607.21267)

### Inferences
- **Fine-tune data.** A T4-trainable path is to fine-tune RF-DETR-S or YOLO-n/s on `basketball-player-detection-3` (broadcast NBA, judging by the jersey crops and sample clips). The Arizona and phone datasets add close-range ball/rim variety, but they are a different camera domain.
- **Commercial use.** DeepSportradar, PL-NBA and Basketball-51 (license unknown) are research-only or uncertain. Don't ship weights trained on them in a commercial product without checking terms.

### Gaps
- Image counts and licenses for all Universe datasets could not be verified (403 on Universe pages).
- The DeepSportradar image count was not checked.
- No large, permissively licensed broadcast basketball detection dataset with ball and rim boxes was found.

## Q5. Recommended heuristics: shot zones, cooldowns, in-front-of-rim vs through-rim, ball-in-basket confirmation

### Takeaway
Combine the two families:
- Use detector action/event classes (Roboflow-style) to trigger and confirm.
- Use rim-relative ball geometry (avishah3-style zones, normalized by rim size) as a second vote.
- Use debounces, deadlines and cooldowns expressed in seconds (× fps), not frames.

Treat "ball crossed rim line inside rim x-range" as necessary but not sufficient, because 2D cannot separate in-front-of-rim from through-rim. Require a downstream cue: ball-in-basket detections, ball exiting below the rim inside a narrow x-band, or a plausible fall speed.

### Cited Findings
**Zone definitions (avishah3, as multiples of hoop box w/h)**
- Up zone: x ± 4w, y from −2h to −0.5h relative to the hoop center.
- Down zone: y > +0.5h.
- Rim line is the box top. Rim x-range is ±0.4w, plus 10 px.
- Source: [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py)

**Timing and debounce (Roboflow)**
- Starts need 3 consecutive frames of a jump-shot or layup/dunk class. A make needs 2 consecutive ball-in-basket frames.
- Make deadline is 1.7 s. Minimum gap between starts is 0.5 s. Post-make cooldown is 0.5 s. All values are scaled by video fps.
- Source: [tools.py](https://github.com/roboflow/sports/blob/feat/basketball/sports/basketball/tools.py); [notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)

**In front of the rim vs through it (Roboflow shot evaluator)**
- Release detection: the ball separates from the wrist by 0.35 m while moving up, and a projected arc points toward the rim box. This filters dribbles and pump fakes.
- Scale: pixels-per-meter comes from the rim's 18-inch (0.4572 m) inner diameter versus its median box width.
- Behind-net occlusion is resolved by fall speed on reappearance:
  - 10-90% of free-fall speed = net make
  - about 100% = behind-rim airball
  - about 0% = random court ball
- Rim bounces: a bounce within 1 rim-width of the net that then goes in is a rattled make. A high bounce away from the hoop is a rattled miss.
- Ambiguous events are tagged as rattled or occluded.
- Source: [shot evaluator](https://roboflow.com/blog/how-to-build-an-ai-basketball-shot-evaluator)
- A proposed next step (not built) is a rim-keypoint model (about 150 images) to replace the rim bounding box. — [shot evaluator](https://roboflow.com/blog/how-to-build-an-ai-basketball-shot-evaluator)

**Noise filters (avishah3)**
- Reject ball jumps larger than 4× the box diagonal within 5 frames.
- Enforce near-square ball boxes (aspect ratio ≤ 1.4).
- Allow lower ball confidence (0.15) near the hoop, where blur and occlusion are worst.
- Source: [utils.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/utils.py), [shot_detector.py](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker/blob/master/shot_detector.py)

### Inferences
These are recommendations for a broadcast, T4 project, synthesized from the above.

1. **Rim-relative coordinates.** Each frame, transform the ball center to `((x − rim_cx)/rim_w, (y − rim_cy)/rim_h)` using that frame's rim detection, smoothed (e.g. EMA/median over 3-5 frames). Absolute-pixel trajectories are corrupted by pans and zooms. This also replaces the unscaled 10-pixel tolerance with a rim-width fraction.
2. **Rim selection.** Choose the active rim as the one nearest the ball at the moment the ball enters an up zone, with highest confidence breaking ties. This handles two-rim wide shots.
3. **Attempt trigger (OR of two signals).**
   - (a) A detector action class (`player-jump-shot` / `player-layup-dunk`) for 3 or more frames.
   - (b) The ball enters the rim up-zone (above the rim, within ±a few rim widths) and then descends.
   - Using both recovers tip-ins and putbacks that (a) misses, and attempts where the ball is occluded at release that (b) misses.
4. **Make confirmation.** Count MADE only if both of these hold:
   - (i) `ball-in-basket` appears for 2 or more frames, or the ball crosses the rim line inside ±0.5 rim_w and is next seen below the rim inside a narrow band (±0.5 rim_w).
   - (ii) This happens within about 1.7 s of the start.
   - Use the trajectory-only rule as a fallback when ball-in-basket isn't detected. Log disagreements as "uncertain".
5. **In front of the rim vs through it.** Require the ball to be seen below the rim inside the x-band after crossing. A ball passing in front exits with horizontal momentum and usually reappears outside the band or isn't occluded by the net. If you have pixel scale (rim width = 18 in), apply the fall-speed check from the shot evaluator.
6. **Cooldowns.**
   - Debounce starts at 0.5 s.
   - Wait 0.5 s after a make before re-arming.
   - Close an open attempt as MISSED at the 1.7 s deadline.
   - Express all of these in seconds × fps so 25/30/60 fps broadcasts behave the same.
7. **Replays and cuts.** Detect hard cuts, for example a large frame-histogram difference or sudden disappearance and reappearance of the court-keypoint homography. Reset the state machine and suppress events for N seconds after a cut. The court-keypoint confidence filter already in Roboflow's notebook (> 0.5) can double as a "live court view" gate. No source evaluates this; it is a design suggestion.
8. **Compute on a T4.** One RF-DETR-S or YOLOv8/11-s detector on every frame (or every 2nd frame with tracking interpolation) plus O(1) rule logic is the cheapest viable design. Skip SAM2 tracking, which the Roboflow blog measured at 1-2 FPS on a T4, and skip video transformers.

**Comparison summary**

| Approach | Broadcast robustness | Reported accuracy | T4 compute | Main risk |
|---|---|---|---|---|
| Ball+rim trajectory rules (avishah3) | Low as-is (absolute pixels, single hoop, no cut handling) | 95% make / 97% shot, unvalidated, phone video ([README](https://github.com/avishah3/AI-Basketball-Shot-Detection-Tracker)) | Very low: YOLOv8 + numpy | Pans, occlusion, in-front-of-rim false makes; no license |
| Detection-class state machine (Roboflow) | Medium-high: per-frame cues, no trajectory | None published ([notebook](https://github.com/roboflow/notebooks/blob/main/notebooks/basketball-ai-make-or-miss-jumpshot-detection.ipynb)) | Low-medium: RF-DETR-S per frame (FPS not published) | Missed attempts when action classes don't fire; hosted weights |
| Clip classifier (R(2+1)D-18 on Basketball-51) | Medium, but learns shortcuts | 69.3% 8-way ([arXiv 2610.33263](https://arxiv.org/html/2610.33263)) | Feasible at 112 px | Needs attempt localization first; dataset license unknown |
| Large event benchmarks (BasketEvent / PL-NBA) | Built for broadcast | Overall F1 0.682 (PlayNet); 3pt made/missed F1 about 0.71-0.74 | Impractical (TimeSformer/SAM3/VLM) | Research-only or unreleased data |
| Hybrid (recommended) | Highest expected | Untested; must be measured | Low | Engineering effort on rim-relative normalization and cut detection |

### Gaps
- No source quantitatively compares the trajectory-rule and detection-class methods on the same broadcast clips.
- No published thresholds for scene-cut and replay suppression in basketball shot pipelines were found.
- The "ball seen below rim inside band" rule and the rim-relative normalization are untested here. Validate them on a small hand-labeled set or on play-by-play-aligned clips.
