# Experiment protocol v1.1

## Active M2-F amendment — 2026-12-09

User explicitly stops multi-seed and broad ablation campaigns. H/M1 existing comparisons retained. M2-F optimizes selected own-trained model with one fixed seed per new configuration, expanded train data, measured hardware throughput, validation-only checkpoint/threshold selection, and a locked fresh paired confirmation on available valid sources. Do not train or tune on any past confirmation. Preserve H history; verify freeze code, model and plan hashes fail-closed; report source/block/state/size/count and precision denominators, no claim of independent Bosch result when blocked. No causal claims for combined optimization, no extra seed study required. Follow docs/tasks/M2_F_FINAL_MODEL.md when conflicts with old H research requirements.

Active H task amendment (2026-12-08): TPNet scratch own backbone/FPN/head/assignment/loss, T0–T6 as defined in docs/tasks/M2_H_TPNET.md; external pretrained detectors reference only. Active desktop execution profile supersedes laptop rules. Fresh disjoint confirmation after push freeze; prior M1/M2/M2-R heldouts archived only, no selection or training on them. Partial annotation, state support, precision denominator, paired metrics, seed and source provenance per H task. Historical protocol below retains previous definitions for reproduction; do not overwrite historical results.

Status: proposed, to be frozen after dataset audit and pilot, before official test.

## Research questions

RQ1: which learned representation/classifier works best under matched data and budget?
RQ2: how robust is perception across size, occlusion, domain, noise and time?
RQ3: does using predictions improve defined traffic compliance without unacceptable adverse effects in simulation?

## Classification

GTSRB official train/test. Verify counts and source; split official train by original sign track (target ~80/20 stratified groups; report actual split). Preserve official test, no tuning on test. If group recovery unavailable, stop and document, seek original dataset; do not silently use random near-duplicate frames. Duplicates/near-duplicates audit. All methods use same manifest. HOG+linear SVM E0 supplemental; E1 CNN 32/64/128 conv blocks BN/ReLU/pool, adaptive avg pool 2x2, FC; E2 exact E1 + label-preserving augmentation; E3 residual CNN + E2 augmentation. RGB 64x64; normalization calculated train only. No arbitrary flips (direction labels change). Report exact augmentation probabilities, hyperparams, number parameters, FLOPs if measured, train time and device. E1/E2 same budget and seeds; E3 architectural size changes reported. Select config by validation macro-F1 with predefined tie-breaker latency/size. Repeated seeds 42,43,44 if resources; at least three main configurations, do not represent epochs as independent seeds. Pilot AdamW lr 1e-3 batch128, max40 epochs early stopping patience8; adjust only on development, freeze protocol, state final values. HOG SVM tune on validation, not test.

Light: L0 HSV baseline, L1 small CNN from scratch. Audit CARLA crop mapping and metadata; no assumed numeric IDs. Keep red/yellow/green, unknown, negative if labels support; off not automatically unknown. Split by source sequence/scene or document inability and dedup. Bosch/BDD color labels independently mapped, not blindly mixed. Calibration/reject threshold select on validation. Report coverage/accepted accuracy and errors, not only confidence.

Classification reports: accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, support; mean and sample SD across independent training seeds, individual results, latency with warmup/batch size/hardware. Do not treat frames within a track as independent replications. Final test once protocol and selected model frozen; if all prespecified models evaluated on test for report, no new selection/tuning using test.

## Detection and temporal processing

D0 pretrained baseline for available traffic classes; separate generic sign detector where COCO lacks sign. D1 fine-tune on audited GTSDB/BDD or independently labeled sim train. D2 unified detector optional; same supported class subset/eval images for comparison. Handle incomplete annotations (unlabeled objects not reliable negatives). Detection AP50, AP50:95 where labels permit; per-class precision/recall/AP and size-bin recall. End-to-end: match predicted box to GT by class-agnostic IoU threshold (predefine e.g. 0.5, one-to-one); count correct fine labels with missed detection as failures, also count false positives. Oracle crop classification separate. No averaging unrelated datasets/tasks as a single accuracy.

Tracking: fixed detector; IoU association vs optional ByteTrack. Compare ID switches, fragmentation, IDF1/HOTA only if complete tracking annotations; measure throughput. Temporal filter compare raw vs filtered, flicker and transition latency, especially red-to-green/green-to-red, stale/occluded cases. Match by object track, not global vote over multiple lights.

## Simulation and domain

PerceptionSuite: train/dev/test by scenario/geometry/actor/asset groups, not adjacent frames. Hold out assets and scenario variants, prevent test textures in train. Evaluate visible GT objects; occlusion criteria predefined. Test shared sign class subset for real vs sim, report class counts and support; gap not pure causal domain shift because distributions differ. Train GTSRB -> real test/sim test; optional GTSRB + independent sim train -> both test domains (selected on dev). Robustness bins fixed before evaluation: bbox size, range, view angle, controlled noise/blur, occlusion. Distinguish image perturbation vs physical weather. RGB-depth calibration against GT only in evaluation.

## Closed-loop

B0 controller only, B1 controller + perception no intervention, B2 controller + predicted scene state + supervisor, B3 oracle diagnostic same supervisor (ground truth labels explicitly enabled for diagnostic only). Freeze controller and scenario manifest, seeds, spawn conditions and signal schedules; B0/B1/B2 share vision-only light. Keep geometry input rights same except treatment. Compare identical initial cases; trajectories may diverge, record all. Sync evaluation for repeatability; separate realtime latency. B3 is not a perception result. If controller cannot traverse scenario, report and use a compatible fixed controller across all arms. No checkpoint switches mid comparison.

Metrics: per approach red violation, STOP compliance, overspeed duration and exceedance, true/missed/false interventions (define event windows), stop position error, release delay, progress/completion, collision and timeout, inference latency p50/p95, frame age. Count failures and missing infrastructure runs separately with denominators; no cherry-picking. Red violation zero with permanent stop is not success. Calibrate speed/brake control in simulator before intervention test. Predefine scenario-specific success/timeout, paired case comparisons; use episode-level summaries. No claims of road safety.

## Evidence format

Each run: id, git commit, dataset manifest SHA, model config and checkpoint SHA, seed(s), split, versions, hardware, commands, metric JSON/CSV, logs, confusion matrix/plots, failure cases. Do not commit private data or huge weights. Save small reproducible results and instructions to obtain artifacts. Missing results marked NOT_RUN/BLOCKED, never zero or made-up. 
