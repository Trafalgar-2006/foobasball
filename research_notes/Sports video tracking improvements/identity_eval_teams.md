# Reducing identity fragmentation, evaluating tracking quality, and upgrading unsupervised team classification in broadcast football/basketball (open-source, free Colab T4, 2024-2026)

Context for the report writer: the pipeline under discussion uses Ultralytics BoT-SORT with sparse-optical-flow GMC, a 3 s track buffer and ReID OFF. It applies two post-hoc fixes: it splits a track when its kit-colour team label flips for good, and it merges never-overlapping tracklets that share a (team, jersey number). Measured results: 694 identities in a 10-min panning football clip, and 1,149 identities plus 441 kit-change splits in a 14-min basketball quarter. Team classification takes the median Lab torso colour (L weighted x0.25), runs KMeans with k=2, then a per-track majority vote, and drops kit-colour outliers. The project is AGPL-3.0. All research was done on 2026-11-13.

## 1. Appearance ReID for sports (same-kit teammates): which open models, licences, measured gains inside BoT-SORT / Deep OC-SORT / BoxMOT, and can ReID veto swaps?

### Takeaway
Turning on ReID inside BoT-SORT gives only small published gains: +1.7 HOTA on SportsMOT and -0.2 on SoccerNet with oracle boxes. The reason is structural. BoT-SORT (and Deep-EIoU) fuse costs as `min(IoU_dist, emb_dist)` and only use appearance for boxes that already overlap. Appearance can therefore never veto an IoU-favoured swap, and it can never re-link a player who left the frame. Sports-trained ReID gives large gains in ReID-first trackers or in offline linking: PRTreID in StrongSORT added +9.8 AssA and +9.3 IDF1 on SoccerNet. However, the ready-made sports ReID weights are trained on NC-licensed (SportsMOT) or NDA-gated (SoccerNet) data, so they carry licence risk. Licence-clean code exists: torchreid (MIT), BoxMOT (AGPL-3.0), roboflow/trackers (Apache-2.0) and CLIP-ReID (MIT).

### Cited Findings
**How fusion works (the veto question)**
- Ultralytics BoT-SORT `get_dists` works in four steps:
  - It computes the IoU distance and a proximity mask `dists > (1 - proximity_thresh)`.
  - It computes `emb_dists = embedding_distance(...) / 2.0`, then sets `emb_dists[emb_dists > (1 - appearance_thresh)] = 1.0` and `emb_dists[dists_mask] = 1.0`.
  - It fuses with `dists = np.minimum(dists, emb_dists)`.
  - Result: appearance can only lower a pair's cost, and only for spatially overlapping pairs. File header: "Ultralytics AGPL-3.0 License". — [ultralytics/trackers/bot_sort.py](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/trackers/bot_sort.py)
- BoT-SORT track features are smoothed by exponential moving average with `alpha = 0.9` (`BOTrack.update_features`). — [bot_sort.py](https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/trackers/bot_sort.py)
- The Ultralytics docs define `proximity_thresh` as the "Minimum IoU required for a valid ReID match. Ensures spatial closeness before using appearance cues". ReID is "Disabled by default" to "minimize overhead". `model: auto` uses detector features and "otherwise falls back to `yolo26n-cls.pt`". Custom `.pt`, `.torchscript`, `.onnx`, `.engine` or OpenVINO embedding models are accepted. Pre-built encoders such as `yolo26n-reid.onnx` (448 px, 2.8M params, 2.0B FLOPs) download automatically. `sparseOptFlow` is BoT-SORT's default GMC. — [Ultralytics track docs](https://docs.ultralytics.com/modes/track/)
- Deep-EIoU, the sports tracker that GTA builds on, uses the same min fusion: `dists = np.minimum(ious_dists, emb_dists)`, with the same appearance-threshold and proximity masking. Its expansion-IoU scales are 0.7 then 0.8 over 2 iterations in the first association, and 0.5 in the second. The file has no licence header. — [Deep-EIoU tracker code](https://raw.githubusercontent.com/hsiangwei0903/Deep-EIoU/main/Deep-EIoU/tracker/Deep_EIoU.py)
- The Deep-EIoU repo shows no licence file. It uses a YOLOX detector and OSNet ReID weights named `sports_model.pth.tar-60` (Google Drive). It adds an offline interpolation step (`tools/sport_interpolation.py`). — [Deep-EIoU repo](https://github.com/hsiangwei0903/Deep-EIoU)
- In DeepSORT, an association is "admissible if it is within the gating region of both metrics": a Mahalanobis gate at 95% and a cosine appearance gate whose threshold is tuned on a separate training set. Admissible pairs are combined as a λ-weighted sum. A matching cascade gives priority to recently seen tracks. Afterwards, an IoU association runs "on the set of unconfirmed and unmatched tracks of age n=1". So appearance works as a hard gate (a veto) in the cascade, but the IoU fallback for age-1 tracks bypasses it. — [DeepSORT (ar5iv 1703.07402)](https://ar5iv.labs.arxiv.org/html/1703.07402)

**Measured gains when ReID is plugged into trackers**
- roboflow/trackers is Apache-2.0 ("Ship it inside closed-source products"). HOTA with default parameters (MOT17 / SportsMOT / SoccerNet / DanceTrack):

  | Tracker | MOT17 | SportsMOT | SoccerNet | DanceTrack |
  |---|---|---|---|---|
  | SORT | 58.4 | 70.8 | 81.6 | 47.2 |
  | ByteTrack | 60.1 | 73.0 | 84.0 | 53.3 |
  | OC-SORT | 61.9 | 71.7 | 78.4 | 54.1 |
  | C-BIoU | 63.0 | 73.1 | 82.6 | 56.7 |
  | BoT-SORT | 63.7 | 73.8 | 84.5 | 57.8 |
  | BoT-SORT + ReID | 63.9 | 75.5 | 84.3 | 57.0 |
  | McByte (needs torch, SAM, Cutie) | 64.1 | 76.5 | 85.0 | 67.2 |

  SoccerNet rows use oracle GT boxes; the other datasets use YOLOX detections. Only BoT-SORT uses ReID, via the `trackers[reid]` extra and e.g. `reid_model="fastreid_mot17_sbs50"`. — [roboflow/trackers](https://github.com/roboflow/trackers)
- BoxMOT is AGPL-3.0, and "Each integrated detector and segmentor retains its own upstream license". Current release line is v12.0.0, which needs `ultralytics>=8.4.58` and Python 3.10-3.13. SportsMOT-val results (HOTA / MOTA / IDF1):

  | Tracker | HOTA | MOTA | IDF1 |
  |---|---|---|---|
  | occluboost | 83.17 | 97.48 | 89.36 |
  | hybridsort | 81.14 | 98.07 | 81.88 |
  | strongsort | 79.80 | 97.31 | 80.27 |
  | deepocsort | 79.51 | 97.94 | 79.59 |
  | botsort | 76.93 | 98.11 | 78.30 |
  | ocsort | 76.34 | 96.60 | 75.64 |
  | boosttrack | 76.32 | 97.08 | 77.82 |
  | sfsort | 75.73 | 98.39 | 72.99 |
  | bytetrack | 67.93 | 97.25 | 76.90 |

  The page states no FPS, hardware, detector or ReID weights for this table. — [BoxMOT README](https://github.com/mikel-brostrom/boxmot)
- BoxMOT ReID weights download automatically. Options include `lmbn_n_cuhk03_d.pt` (lightweight), `osnet_x0_25_msmt17.pt` and `clip_market1501.pt` (heavy, CLIP-ReID). Export to ONNX, OpenVINO, TorchScript and TensorRT is supported. The list differs between versions. — [boxmot on PyPI 10.0.59](https://pypi.org/project/boxmot/10.0.59/), [10.0.40](https://pypi.org/project/boxmot/10.0.40)
- PRTreID (MMSports 2023, arXiv 2401.09942) is a part-based multi-task model covering ReID, team affiliation and role. Backbone: HRNet-W32. It was trained on SoccerNet-Tracking (57 train videos; ReID split of 1,352 train IDs and 16,217 images).
  - ReID mAP / R1 on their SoccerNet-derived set:

    | Model | mAP | R1 |
    |---|---|---|
    | BoT | 62.63 | 80.24 |
    | PCB | 63.61 | 80.39 |
    | BPBreID | 71.43 | 89.31 |
    | PRTreID | 72.59 | 89.57 |

  - Tracking on the SoccerNet test set with YOLOv8 detections:

    | Tracker | HOTA | AssA | IDF1 | IDs |
    |---|---|---|---|---|
    | StrongSORT | 54.86 | 48.79 | 65.1 | 2178 |
    | StrongSORT++ | 56.21 | 50.27 | 66.53 | 2106 |
    | PRT-Track | 59.77 | 58.55 | 74.44 | 1428 |

    PRT-Track's DetA was lower, so the gain comes from association.
  - With oracle boxes: StrongSORT 83.75 vs PRT-Track 90.77 HOTA.
  - The ReID head adds "a very small computational overhead". No FPS is reported. — [PRTreID (ar5iv)](https://ar5iv.labs.arxiv.org/html/2401.09942), [arXiv abstract](https://arxiv.org/abs/2401.09942)
- PRTreID is the default ReID in the SoccerNet game-state baseline: `modules/reid: prtreid`, `modules/track: bpbreid_strong_sort`. That repo is GPL-3.0. — [sn-gamestate config](https://raw.githubusercontent.com/SoccerNet/sn-gamestate/main/sn_gamestate/configs/soccernet.yaml), [sn-gamestate](https://github.com/SoccerNet/sn-gamestate)

**ReID models and their licences**
- torchreid (deep-person-reid) is MIT ("Copyright (c) 2018 Kaiyang Zhou"). The last version mentioned is v1.4.0 (Apr 2021); the last news item is Aug 2022 (ONNX, OpenVINO and TFLite export). — [LICENSE](https://raw.githubusercontent.com/KaiyangZhou/deep-person-reid/master/LICENSE), [repo](https://github.com/KaiyangZhou/deep-person-reid)
- OSNet compute at 256x128: x0_75 is 1.3M params and 0.57 GFLOPs; x0_5 is 0.6M and 0.27 GFLOPs. x1_0 (about 0.98 GFLOPs) and x0_25 (about 0.08 GFLOPs) were read from a partially elided table.
  - Cross-domain Rank-1 (mAP), trained on MSMT17 and tested on Market / Duke:

    | Model | Market | Duke |
    |---|---|---|
    | osnet_x1_0 | 66.6 (37.5) | 66.0 (45.3) |
    | osnet_x0_25 | 59.9 (31.0) | 61.5 (39.6) |
    | osnet_ain_x1_0 | 70.1 (43.3) | 71.1 (52.7) |

  - The model-zoo page states no usage terms for the weights. — [torchreid MODEL_ZOO](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO)
- CLIP-ReID is MIT and is built on TransReID, CLIP and CoOp. Weights exist for MSMT17, Market, Duke, Occluded-Duke, VeRi and VehicleID. ViT-CLIP-ReID-SIE-OLP reaches 86.7% mAP / 91.1% R1 on MSMT17 with re-ranking. No speed figures are given. — [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID)
- The SoccerNet ReID challenge code (sn-reid) is MIT and "is a fork of the Torchreid framework".
  - Data: "340.993 players thumbnails ... from 400 soccer games within 6 major leagues".
  - Task: match players "across multiple camera viewpoints depicting the same action". It is replay matching, not tracking re-entry.
  - The README notes that "soccer players from the same team have very similar appearance, which makes it hard to tell them apart".
  - Leaderboard: the 2022 baseline scored mAP 59.11 / R1 48.41. A 2023 entry labelled "Baseline (Inspur)" scored mAP 91.68 / R1 89.41; the label is ambiguous on the page. — [sn-reid](https://github.com/SoccerNet/sn-reid)
- Some SoccerNet video downloads "require password from NDA" through the SoccerNet pip package. — [SoccerNet on PyPI](https://pypi.org/project/SoccerNet)

### Inferences
**Why online ReID won't fix this pipeline's main problem**
- With `np.minimum` fusion plus the `proximity_thresh` IoU mask, turning on `with_reid` in Ultralytics BoT-SORT cannot re-link a player who leaves a panning frame and re-enters elsewhere, because the boxes do not overlap. That is the dominant fragmentation mode in the 694-ID football clip.
- The published gain for BoT-SORT+ReID (+1.7 HOTA SportsMOT, -0.2 SoccerNet) is consistent with this. Expect small gains at a per-detection encoder cost.
- Rough cost of that encoder pass:
  - `yolo26n-reid.onnx` costs 2.0 GFLOPs per crop.
  - OSNet x0_25 costs about 0.08 GFLOPs per crop.
  - Example workload: 10 min at 25 fps with about 15 people per frame is about 225k crops. With OSNet x1_0 that is about 220 TFLOP. A T4's FP32 peak is about 8.1 TFLOPS (NVIDIA datasheet, https://www.nvidia.com/en-us/data-center/tesla-t4/, not re-verified this session), so this is minutes of compute, not hours. Video decode and cropping will probably dominate.

**Adding a veto**
- No mainstream tracker gives appearance a complete veto. DeepSORT's cascade is a veto, but its IoU fallback for age-1 tracks is not.
- A veto is a small patch: subclass `BOTSORT` and override `get_dists`, call `super()`, then set `dists[raw_emb_dist > VETO] = 1.0`. Optionally also set `dists[track_team != det_team] = 1.0` when both team labels are confident. This is about 10-15 lines and AGPL-compatible because Ultralytics itself is AGPL.
- Registering the subclass likely means replacing the `"botsort"` entry in Ultralytics' tracker map. That location was not verified in this session.
- The team veto directly targets cross-team swaps. Many of the 441 basketball "kit-change splits" are plausibly swaps during occlusion, not true kit changes.
- Risk: colour-label noise causes false vetoes and therefore more fragments. Apply the veto only when both labels are high-confidence.

**Which ReID for same-kit teammates**
- Pedestrian-trained ReID (MSMT17, Market, Duke) mostly encodes clothing colour, so it adds little between same-kit teammates. That is consistent with the sn-reid README's difficulty note and with the small BoT-SORT+ReID gain above.
- Sports-trained part-based ReID (PRTreID) is the only published case found with large association gains: +9.8 AssA and +9.3 IDF1 over StrongSORT on SoccerNet.
- Licence-clean route: take torchreid OSNet (MIT, ImageNet-pretrained) and fine-tune it per video on the pipeline's own tracklets. Positives are crops from the same tracklet; negatives are crops from tracklets that co-occur in the same frame. This avoids weights derived from NC or NDA data. Unpublished for this exact setup; expected cost is tens of minutes on a T4.

#### Licence roll-up (all questions)
- **AGPL-compatible code:**
  - Ultralytics (AGPL-3.0), BoxMOT (AGPL-3.0), torchreid (MIT), CLIP-ReID (MIT), sn-reid (MIT), GTA-link (MIT), TrackEval (MIT), roboflow/sports (MIT), roboflow/trackers (Apache-2.0).
  - StrongSORT, AFLink/GSI and sn-gamestate are GPL-3.0. They can be combined with AGPL-3.0 under GPLv3/AGPLv3 §13 (GNU licence list, https://www.gnu.org/licenses/license-list.html, not re-verified this session).
  - SigLIP weights are Apache-2.0.
- **Flags:**
  - Deep-EIoU has no licence file, so it is all-rights-reserved by default. Reimplement the idea; don't copy the code.
  - The OSNet `sports_model.pth.tar-60` weights used by Deep-EIoU and GTA were trained on SportsMOT, which is CC BY-NC 4.0 (treat as non-commercial).
  - PRTreID weights come from SoccerNet data, which is NDA-gated.
  - torchreid and CLIP-ReID model-zoo weights inherit the terms of the Market, Duke and MSMT17 datasets, which were not verified (see Gaps).

### Gaps
- No published head-to-head was found for OSNet vs CLIP-ReID vs PRTreID plugged into BoT-SORT or Deep OC-SORT on the same sports benchmark with fixed detections. BoxMOT's SportsMOT table does not state the ReID weights or detector, and no FPS or hardware is given.
- No paper or README was found for BoxMOT's new "occluboost" tracker, despite its top SportsMOT-val HOTA (83.17).
- The training data and licence of Ultralytics' `yolo26n-reid.onnx` encoder were not stated on the docs page.
- Usage terms for the Market-1501, DukeMTMC and MSMT17 datasets, and therefore for torchreid and CLIP-ReID zoo weights, were not checked in this session.
- Deep OC-SORT's exact cost formula (appearance weighting) was not verified in this session. Only the DeepSORT gating and the BoT-SORT/Deep-EIoU min fusion were verified from source.
- McByte (roboflow/trackers, SAM+Cutie) has the best SportsMOT HOTA in that table (76.5), but its T4 runtime and memory are not reported.

## 2. Offline/global tracklet association (GTA, StrongSORT AFLink/GSI, sn-gamestate/TrackLab): how to bolt onto existing tracklets, team/number constraints, runtime

### Takeaway
GTA is the best-evidenced bolt-on. It is a plug-and-play offline tracklet splitter (DBSCAN on OSNet embeddings) plus a connector (hierarchical merging by mean cosine distance, never merging tracklets that overlap in time). It added +6.28 HOTA / +12.40 IDF1 to ByteTrack and +3.83 / +6.70 to Deep-EIoU on SportsMOT. Most of the gain comes from the connector. The code is MIT and takes MOT-format text files, but two caveats apply. Its spatial constraint assumes a fixed camera, so for panning video it must be disabled or moved to pitch coordinates. Its default ReID weights are trained on SportsMOT data, which is non-commercial. AFLink/GSI are cheap but appearance-free and pedestrian-trained. The sn-gamestate/TrackLab pipeline is heavy and GPL-3.0. Borrow its tracklet-voting ideas rather than the stack.

### Cited Findings
**GTA paper**
- Paper details: Sun, Huang, Yang, Jiang and Hwang, arXiv 2411.08216, 12 Nov 2024, ACCV 2024 MLCSA Workshop. Described as an appearance-based, "plug-and-play" refinement for any tracker. It reports SportsMOT HOTA 81.04% (SOTA) and SoccerNet HOTA 79.41 to 83.11. — [arXiv 2411.08216](https://arxiv.org/abs/2411.08216)
- Splitter: DBSCAN with cosine distance on each tracklet's per-box OSNet embeddings, with s=5, ε=0.6 and at most k=3 clusters (extra clusters are merged). Outliers are assigned to the nearest cluster instead of being dropped. — [GTA paper (HTML)](https://arxiv.org/html/2411.08216v1)
- Connector:
  - The distance is the mean pairwise cosine distance between all box embeddings of two tracklets. It is forced to 1 if the tracklets overlap in time.
  - A spatial constraint forces distance 1 if the displacement between one tracklet's end box and the other's start box exceeds β·(the max horizontal or vertical box spread in the video). β=1 for SportsMOT and 0.7 for SoccerNet; the paper assumes a fixed camera.
  - Hierarchical merging repeats until no pair's distance is under α=0.4. — [GTA paper (HTML)](https://arxiv.org/html/2411.08216v1)
- ReID model: OSNet "trained on SportsMOT dataset". SoccerNet experiments use oracle detections; SportsMOT uses YOLOX detections. No runtime is reported. — [GTA paper (HTML)](https://arxiv.org/html/2411.08216v1)
- GTA results (HOTA / AssA / IDF1 / IDsw):

  | Dataset | Base tracker | Base | + GTA |
  |---|---|---|---|
  | SportsMOT | SORT | 56.28 / 42.67 / 58.83 / 5180 | 66.52 / 59.59 / 77.37 / 3547 |
  | SportsMOT | ByteTrack | 63.46 / 51.81 / 70.76 / 3147 | 69.74 / 62.61 / 83.16 / 2107 |
  | SportsMOT | Deep-EIoU | 77.21 / 67.63 / 79.81 / 2909 | 81.04 / 74.51 / 86.51 / 2737 |
  | SoccerNet | SORT | 65.89 / 57.15 / 68.56 / 3281 | 72.73 / 69.62 / 81.24 / 1374 |
  | SoccerNet | ByteTrack | 67.30 / 60.38 / 73.22 / 4558 | 71.97 / 69.03 / 82.67 / 3149 |
  | SoccerNet | Deep-EIoU | 79.41 / 71.55 / 78.40 / 2803 | 83.11 / 78.38 / 84.66 / 2188 |

  DetA is essentially unchanged, so the gains come purely from association. — [GTA paper (HTML)](https://arxiv.org/html/2411.08216v1)
- GTA ablation, HOTA gain from the connector alone vs splitter plus connector:

  | Dataset | Base tracker | Connector only | Splitter + connector |
  |---|---|---|---|
  | SportsMOT | ByteTrack | +6.05 | +6.28 |
  | SportsMOT | Deep-EIoU | +3.27 | +3.83 |
  | SoccerNet | ByteTrack | +3.75 | +4.67 |
  | SoccerNet | Deep-EIoU | +2.60 | +3.70 |

  — [GTA paper (HTML)](https://arxiv.org/html/2411.08216v1)

**GTA-link code**
- Licence and inputs: MIT. Takes MOT-format txt files (one per sequence) plus a MOT17-style dataset folder of frames.
- Two-step CLI:
  - `generate_tracklets.py --model_path ... --data_path ... --pred_dir ... --tracker ...` extracts embeddings into pkl files.
  - `refine_tracklets.py --use_split --min_len 100 --eps 0.6 --min_samples 10 --max_k 3 --use_connect --spatial_factor 1.0 --merge_dist_thres 0.4` refines them.
- Default ReID checkpoint is `sports_model.pth.tar-60` (OSNet "trained on the SportsMOT dataset"); you can train and load your own.
- Tested on Python 3.8, PyTorch 2.3.0 / CUDA 11.8 and torchreid 1.4.0. No runtime or speed info is given. — [sjc042/gta-link](https://github.com/sjc042/gta-link)

**StrongSORT AFLink / GSI**
- Licence: GPL-3.0.
- AFLink associates "short tracklets into complete trajectories" and is "the first global link model without appearance information". GSI is interpolation based on Gaussian process regression.
- Both "can be plugged into various trackers with a negligible extra computational cost (591.9 and 140.9 Hz, respectively, on MOT17)". StrongSORT++ ranked first on MOT17 and MOT20 HOTA/IDF1, ahead of second place by 1.3-2.2.
- The checkpoint is `AFLink_epoch20.pth`, and "MOT17_trainval_GT_for_AFLink" is provided to train and evaluate it. No standalone input-format documentation exists for other trackers. — [dyhBUPT/StrongSORT](https://github.com/dyhBUPT/StrongSORT)

**sn-gamestate / TrackLab**
- Licence and history: GPL-3.0. On 2026-05-01 it was updated to TrackLab 1.3.24 "to fix broken GS-HOTA evaluation".
- Environment: Python 3.9. The conda option pins PyTorch 1.13.1, torchvision 0.14.1 and CUDA 11.7.
- Calibration defaults to TVCalib, with PnLCalib and NBJW added as options on 2024-07-10. Jersey numbers come from MMOCR.
- No GPU, memory or per-video runtime figures are given, and there is no documented custom-video workflow. — [SoccerNet/sn-gamestate](https://github.com/SoccerNet/sn-gamestate)
- sn-gamestate pipeline order (`soccernet.yaml`): bbox_detector (`yolo_ultralytics`), reid (`prtreid`), track (`bpbreid_strong_sort`), pitch and calibration (`nbjw_calib`), jersey_number_detect (`mmocr`), tracklet_agg (`voting_role_jn`), team (`kmeans_embeddings`), team_side (`mean_position`).
  - State is saved to `states/${experiment_name}.pklz`, and `state.load_file` reloads it. To reuse a saved state, "remove from the pipeline all modules that should not be run again".
  - Batch sizes: detector 8, reid 64, track 64, jersey 8, calibration 1. — [soccernet.yaml](https://raw.githubusercontent.com/SoccerNet/sn-gamestate/main/sn_gamestate/configs/soccernet.yaml)
- GS-HOTA similarity is LocSim × IdSim.
  - LocSim is a Gaussian on pitch distance with τ=5 m.
  - IdSim is 1 only if role, team and jersey number all match. Non-players and unseen numbers must be output as null. — [sn-gamestate](https://github.com/SoccerNet/sn-gamestate)

### Inferences
**Expected gains**
- The closest published analogue to this pipeline (motion-only BoT-SORT, ReID off) is ByteTrack+GTA: +4.7 to +6.3 HOTA, +9.5 to +12.4 IDF1, and 31-33% fewer ID switches.
- GTA was tested on 20-30 s clips (SportsMOT averages 485 frames). On 10-14-min clips with about 700-1,150 tracklets there are far more candidate pairs, so wrong merges between same-kit teammates become more likely.
- Mitigations: use a stricter α (try 0.3-0.4) plus hard cannot-links.

**How to bolt it on (about 1 day of effort)**
1. Export the Ultralytics tracks to MOT txt as `frame,id,x,y,w,h,conf,-1,-1,-1`. Dump frames or adapt the loader to read the video.
2. Run GTA's embedding step.
3. Replace the kit-colour-flip split with GTA's DBSCAN splitter. Optionally require that a colour flip coincides with an embedding-cluster change.
4. In the connector's distance matrix, add the cannot-link constraints below.
5. Set `--spatial_factor` large to disable the fixed-camera constraint for panning broadcast. Better: compute the constraint in pitch coordinates if a homography exists.

**Cannot-link constraints for step 4**
- Set distance = 1 for different team labels.
- Set distance = 1 when both tracklets have confident jersey readings that differ.
- Optionally lower the distance for an equal confident number. The existing (team, number) merge then becomes a special case.

**Runtime**
- Embedding extraction is the dominant cost (see the Q1 compute estimate; subsample to every 2nd-5th frame).
- DBSCAN per tracklet is cheap.
- The connector needs an N×N matrix for N≈1,000. Use mean L2-normalised embeddings per tracklet rather than all-pairs box distances to keep it at seconds. This is an estimate; no published runtime exists.

**Alternatives**
- AFLink is appearance-free and its checkpoint is tied to MOT17 pedestrian ground truth. It relies on spatio-temporal continuity in image coordinates, so it is unlikely to bridge long off-screen gaps in panning video. Low priority.
- GSI fills missed detections. That helps DetA and MOTA, not identity count.
- Re-running sn-gamestate on existing tracklets would mean converting them into TrackLab's state format and accepting GPL-3.0, PyTorch 1.13 pins and heavy modules (HRNet-W32 PRTreID, MMOCR, calibration). On a free T4, borrow the ideas instead:
  - per-tracklet voting for role and jersey number (`voting_role_jn`);
  - KMeans on mean per-tracklet ReID embeddings for team (`kmeans_embeddings`);
  - team side from mean position (`mean_position`).

### Gaps
- No runtime for GTA (paper or repo), AFLink/GSI on sports data, or the sn-gamestate pipeline per video on any GPU.
- GTA was not evaluated on panning broadcast clips longer than about 30 s, or with team or jersey constraints. All SoccerNet GTA numbers use oracle boxes.
- TrackLab's own licence and its API for injecting external tracklets were not verified (only sn-gamestate's GPL-3.0 and its config were checked).
- The training data and licence of the GTA/Deep-EIoU `sports_model.pth.tar-60` weights are only described as "trained on SportsMOT". No explicit weight licence was found.
- The GS-HOTA baseline numbers (arXiv 2404.11335) were not retrieved.

## 3. Evaluation without big labelling budgets: TrackEval (HOTA/IDF1/AssA), how many frames to annotate, proxy benchmarks (SportsMOT / SoccerNet-tracking), dataset licences

### Takeaway
Use TrackEval (MIT, numpy+scipy only) or roboflow/trackers' `trackers eval` (Apache-2.0) on MOTChallenge-format labels. Two cheap annotation designs are available:
- Short dense windows annotated in CVAT track mode, with keyframes plus linear interpolation, chosen to contain exits and re-entries.
- Full-length sparse identity labels at 1 fps, which has precedent in the TAO benchmark.

SportsMOT (CC BY-NC 4.0, no redistribution) is the most accessible proxy for basketball and football. SoccerNet-tracking is NDA-gated, but it includes a full-half sequence suited to long-term ID evaluation.

### Cited Findings
**Tools**
- TrackEval:
  - Licence: "released under the MIT License". Minimum requirements are numpy and scipy.
  - Metrics: HOTA (with DetA, AssA, LocA, DetRe/DetPr, AssRe/AssPr), CLEARMOT (MOTA, MOTP, MT, ML, Frag), Identity (IDF1, IDP, IDR), VACE and Track mAP.
  - Custom data: convert to MOTChallenge format; "for many cases you will want to use the argument `--DO_PREPROC False`". Runs via `scripts/run_mot_challenge.py`.
  - Speed: more than 10x faster than MOTChallengeEvalKit and py-motmetrics; MOT17-train on 1 core takes 9.64 s vs 66.23 s. — [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- roboflow/trackers `trackers eval` "computes CLEAR, HOTA, and Identity metrics against ground-truth annotations", reports per-sequence and combined scores, and is Apache-2.0. — [roboflow/trackers](https://github.com/roboflow/trackers)
- CVAT track mode: a rectangle drawn in track mode is interpolated on the following frames, with navigation between keyframes. — [CVAT docs, track mode](https://docs.cvat.ai/docs/annotation/manual-annotation/modes/track-mode-basics/)
- A third-party CVAT guide adds detail (third-party mirror, so verify against the official docs):
  - interpolation is linear by default, so add keyframes where direction or speed changes;
  - `K` toggles a keyframe, and Split/Merge track tools exist. — [CVAT guide mirror](https://www.mintlify.com/cvat-ai/cvat/annotation/advanced-tools)

**How sparsely you can annotate**
- The TAO benchmark annotates at 1 fps. Its dataset table lists "640x480 1 88,605" for TAO. — [TAO paper (arXiv 2005.10356)](https://arxiv.org/pdf/2005.10356.pdf)
- LaGOT re-evaluated five trackers on LaSOT with 30 fps annotations vs subsampled annotations. The mean relative error of success AUC was only 0.237%, so 10 fps annotation was sufficient. This is single-object tracking, not MOT. — [LaGOT / "Beyond SOT" (arXiv 2212.11920)](https://arxiv.org/pdf/2212.11920)

**Proxy datasets and licences**
- SportsMOT:
  - Licence: CC BY-NC 4.0, and "You agree not to distribute the SportsMOT dataset without prior written permission".
  - Access: full data requires Codalab sign-up; a sample is on OneDrive and Baidu.
  - Contents: 240 clips (basketball, football, volleyball), 720p at 25 fps, averaging 485 frames, "no shot changes". Basketball averages 845.4 frames and 10 tracks per video; football averages 673.9 frames and 20.5 tracks.
  - Format and evaluation: MOT17 format with a TrackEval-based kit. — [MCG-NJU/SportsMOT](https://github.com/MCG-NJU/SportsMOT)
- SoccerNet-Tracking has 200 sequences of 30 s plus a full half-time for long-term tracking. — [SoccerNet-Tracking paper (arXiv 2204.06918)](https://arxiv.org/abs/2204.06918)
- SoccerNet access: data downloads via `downloadDataTask(task="tracking-2023")`, and some video downloads "require password from NDA". — [SoccerNet on PyPI](https://pypi.org/project/SoccerNet)
- SoccerNet-GSR v1.3 downloads via the SoccerNet package. Its GS-HOTA needs pitch coordinates, role, team and number. — [sn-gamestate](https://github.com/SoccerNet/sn-gamestate)

### Inferences
**What the measured counts imply**
- Football: 694 IDs in 10 min is about 69 new IDs per minute. Against about 25 people on the pitch, that is roughly 28 IDs per real person.
- Basketball: 1,149 IDs for 13 people on court is roughly 88 IDs per person. The 441 kit-change splits account for 38% of all IDs. This is the clearest sign the colour-flip split rule over-fires.
- These ratios ("IDs per expected person", IDs per minute, tracklet-length percentiles, share of identities confirmed by (team, number)) are cheap label-free regression metrics. They are not quality metrics, because over-merging also lowers them.

**Minimum-budget labelled evaluation**
1. Annotate 2-3 windows of about 60 s per sport, about 1,500 frames each at 25 fps. Pick windows with exits and re-entries.
   - Use CVAT track mode with keyframes roughly every 10-25 frames, plus extra keyframes at direction changes and occlusions.
   - This gives full HOTA, DetA, AssA and IDF1 through TrackEval with `--DO_PREPROC False`.
2. Additionally, label identities at 1 fps across the whole clip (TAO-style).
   - Filter both GT and predictions to those frames before running TrackEval.
   - AssA and IDF1 then measure long-range identity consistency across re-entries, which is the actual failure mode.
   - The sparse protocol is blind to a swap and swap-back that both happen between two sampled frames.
3. Use SportsMOT-val (basketball and football) to tune GTA, veto and ReID thresholds.
   - Its non-commercial licence is fine for internal research benchmarking but not for redistributing data or derived weights in a commercial product.
   - Because its clips are short with no shot changes, it under-represents long off-screen gaps.
   - SoccerNet's full-half sequence is the better long-term proxy, if the NDA is acceptable.

### Gaps
- No published study was found that quantifies how sparse (1-5 fps) annotation biases HOTA or IDF1 in multi-object tracking. The 10 fps evidence is single-object (LaGOT).
- No published annotation-time figures were found for CVAT interpolation on sports MOT (person-hours per minute of video).
- Label Studio's video interpolation workflow was not researched in this session.
- The licences of CVAT itself and of MOT17 (relevant to AFLink training data) were not verified.
- TrackEval's current maintenance status and numpy-2 compatibility were not stated on the README.

## 4. Team classification upgrades: SigLIP+UMAP+KMeans (roboflow/sports) cost on T4, k=3 for referees, contrastive per-video embeddings, goalkeepers, head-to-head vs colour clustering

### Takeaway
roboflow/sports' `TeamClassifier` (MIT, SigLIP Apache-2.0) is drop-in and licence-clean:
- It mean-pools SigLIP-base vision features, reduces them with UMAP to 3 dimensions, and runs KMeans with k=2.
- It is fitted once on player crops from every 60th frame.
- It predicts per frame with no track voting, so this pipeline's per-track majority vote should be kept on top.

Referees are handled by a detector class, not a third cluster. Goalkeepers are assigned to the nearest team centroid by position. Learned embeddings reach about 95% team accuracy (PRTreID: 95.17-95.6% with per-video KMeans k=2), and contrastive per-video learning reaches 94-97% (hockey). However, no published head-to-head was found between SigLIP and Lab-colour clustering.

### Cited Findings
**roboflow/sports**
- `TeamClassifier`:
  - model: `SIGLIP_MODEL_PATH = 'google/siglip-base-patch16-224'`, loaded via `SiglipVisionModel`;
  - embeddings: mean of `last_hidden_state`, computed under `torch.no_grad()` in batches (`batch_size=32` default; device `cpu` or `cuda`);
  - clustering: `umap.UMAP(n_components=3)` and `KMeans(n_clusters=2)` with library defaults;
  - `fit` runs `fit_transform` then KMeans fit. `predict` runs `reducer.transform` then KMeans predict. — [roboflow/sports team.py](https://github.com/roboflow/sports/blob/main/sports/common/team.py)
- Soccer example (`main.py`):
  - `STRIDE = 60`; crops of `PLAYER_CLASS_ID` only are collected from every 60th frame, then `team_classifier.fit(crops)` runs once.
  - Detector classes are ball=0, goalkeeper=1, player=2, referee=3. Referees get no team assignment.
  - Goalkeepers are assigned to the team whose player-position centroid is nearer: `0 if dist_0 < dist_1 else 1`.
  - The tracker is `sv.ByteTrack(minimum_consecutive_frames=3)`. Team prediction runs per frame (`team_classifier.predict(crops)`), with "no per-track voting or smoothing". — [roboflow/sports soccer main.py](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py)
- roboflow/sports is MIT. Its player, ball and pitch detectors come from Roboflow Universe datasets whose licences the README does not state. — [roboflow/sports](https://github.com/roboflow/sports)
- SigLIP (`google/siglip-base-patch16-224`): "License: apache-2.0", "0.2B params" (total text+vision), 224x224 input, pre-trained on WebLI. No inference-speed figures are given. — [Hugging Face model card](https://huggingface.co/google/siglip-base-patch16-224)

**Learned embeddings vs colour**
- PRTreID clusters players into two groups per video. Team-affiliation accuracy, using "a two-cluster Kmeans algorithm on foreground embedding of players for each video":

  | Embedding | Team accuracy |
  |---|---|
  | ReID only | 91.87% |
  | ReID + Team | 95.17% |
  | ReID + Team + Role | 95.6% |

  - Role head (player, goalkeeper, referee, staff): accuracy 94.27, precision 74.36.
  - No colour or histogram baseline is reported. The authors "could not compare" with methods that lacked code. — [PRTreID (ar5iv)](https://ar5iv.labs.arxiv.org/html/2401.09942)
- sn-gamestate does team assignment with `team: kmeans_embeddings` (KMeans on PRTreID embeddings) and left/right side with `team_side: mean_position`. Role and jersey are voted per tracklet (`tracklet_agg: voting_role_jn`). — [soccernet.yaml](https://raw.githubusercontent.com/SoccerNet/sn-gamestate/main/sn_gamestate/configs/soccernet.yaml)
- Koshkina, Pidaparthy and Elder (CVPRW 2021) learn per-game contrastive (triplet-loss) player embeddings on Mask R-CNN-segmented players. In hockey they report 94% accuracy after training on a single frame and 97% within 500 frames (about 17 s). They say colour-histogram methods need many frames and fail when kits are similar, and that their method outperforms earlier unsupervised approaches. — [arXiv 2104.10068](https://arxiv.org/abs/2104.10068)

### Inferences
**Cost on a T4 (estimates, no published benchmark)**
- The SigLIP-base vision tower is about 86-93M params, ViT-B/16 class, at roughly 17.6 GFLOPs per 224-px crop. That FLOPs figure is the common ViT-B/16 value, not verified this session. It is about 18x OSNet x1_0.
- Classifying every crop of every frame (about 225k crops per 10 min) would cost about 4 PFLOP. That is roughly 3-5 min in FP16 and much longer in FP32 on a T4.
- The lazy fix keeps cost to seconds:
  - fit on stride-60 crops, about 10 frames' worth of crops per minute;
  - predict on at most 10 sampled crops per tracklet (about 7k-12k crops for 700-1,150 tracklets);
  - majority-vote per tracklet, as the pipeline already does.
- UMAP fit on a few thousand points takes seconds on CPU.
- Effort is about 20 lines, reusing the MIT `TeamClassifier` as is.

**k=3 for referees and goalkeepers**
- No published evidence supports k=3. Referees are usually removed by a detector class (roboflow) or a role head (PRTreID).
- With colour features, a third cluster can just as easily capture a lighting or shadow mode of one team, or a goalkeeper.
- Safer: k=2 on outfield players plus a distance-to-centroid outlier rule (which the pipeline already has), with outliers labelled "other".
- For goalkeepers, use roboflow's nearest-team-centroid rule (better in pitch coordinates) or the goal-side the tracklet occupies.

**Basketball**
- 441 kit-change splits points to per-frame colour noise: occlusion, the court reflecting into the torso crop, and similar-luminance kits.
- Two upgrades should cut most of these splits (unmeasured):
  1. Cluster per-tracklet mean embeddings (SigLIP, or a per-video fine-tuned OSNet) instead of per-crop Lab colours.
  2. Require a flip to persist (hysteresis) and coincide with an embedding-cluster change (GTA splitter) before splitting.

**Contrastive per-video embeddings**
- Koshkina-style or PRTreID-style per-video training is the strongest published approach, but no licence-clean released weights were found.
- Per-video self-supervision from your own tracklets avoids dataset licence issues. Positives are crops from the same tracklet; negatives are crops from opposite-cluster tracklets in the same frame. The same model can then serve both the team and ReID needs.

### Gaps
- No head-to-head numbers were found for SigLIP+UMAP+KMeans vs colour clustering (Lab or HSV) on any public sports dataset. Koshkina's colour-baseline numbers could not be retrieved (CVF PDF returned 403; the arXiv PDF exceeded the fetch size limit).
- No published T4 throughput for SigLIP-base or for roboflow's team-classification mode.
- No published evaluation of k=3 clustering for referees, or of goalkeeper handling accuracy beyond PRTreID's aggregate role accuracy (94.27%).
- The licences of Koshkina et al.'s code (if released) and of Roboflow Universe player-detection datasets and models were not verified.
- No basketball-specific team-classification benchmark was found (PRTreID and roboflow results are football; Koshkina's is hockey).
