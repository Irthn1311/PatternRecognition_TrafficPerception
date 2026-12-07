# M0 — Bootstrap & feasibility (first implementation task)

State: READY_TO_START, no runtime evidence yet. Base: latest main containing this task and execution profile. Work in feature branch(s) of this repo; do not modify AI advanced repo. Commit code and concise evidence, not raw dataset/weights. Do not auto-merge or deploy. No RL training. No waiting for SAC update.

Read [execution profile](../EXECUTION_PROFILE.md) first. Laptop-first (RTX 3050 Ti 4 GB, RAM 16 GB); move only measured resource-limited workloads to RTX 5060 Ti 16 GB. Use branch `feat/m0-bootstrap` (or resume its existing implementation if present). First inspect working tree and origin; do not overwrite local work. Execute actual implementation and tests, not another design-only response. Prioritize B01/B02 and C01/C02 to unblock M1; A01–A04 independently. Verify resource constraints with bounded runs; no full training in M0.

## A. Traffic World smoke

A01: Create minimal environment with pinned MetaDrive; document Python/Panda3D, platform GPU, GL context, asset version; verify Python imports and real RGB capture 640x360 or 960x540; camera hood/driver, HWC uint8 RGB, nonblank, correct orientation. Save raw PNG and annotated preview as evidence. Start small procedural road/generic intersection, no old MapSuite requirement.

A02: Spawn native car/truck, pedestrian/cyclist, cone/barrier using upstream APIs; verify appearance and movement, collision geometry where relevant. Create one STOP or speed sign using own geometry/texture. Record per-actor success/failure. Add motorcycle asset only with clear license; test appearance and kinematic movement; bus not blocking M0. Do not label bicycle as motorcycle. Save example frame(s) and catalog. A complete mixed scene is a target, individual verified cases acceptable M0 with missing status explicit.

A03: Native traffic light test red/green/yellow visible. Implement vision-only light prototype or document blocker; paired same pose/camera/seed compare RGB change and controller observation unaffected by color (state+LiDAR+structured actor context; inspect native masking/policy behavior). Ground truth separate. No claiming B-mode independence before this test.

A04: Minimal scene manifest + cleanup; reset twice, no leaked actor/camera/frame IDs; export RGB and GT bbox/label via projection/instance masks, manually inspect sample clipping and visibility. Depth optional smoke, measure metric calibration before use in supervisor. If graphical environment unavailable, report BLOCKED_RUNTIME and give reproducible commands; no fake rendered screenshot.

## B. Data & ML bootstrap (independent of A)

B01: GTSRB fetch from permitted source; inspect archive/counts/labels/track grouping, hash, train/val manifest, official test preserved. Show class distribution, montage, invalid/duplicate report. If credentials unavailable, document exact download steps and continue synthetic unit tests only; don't treat fixtures as evidence.
B02: implement dataset loader, transforms, simple SignCNN V1, train CLI/module + notebook using same code; one batch forward/backward, small overfit smoke, finite loss, save/load checkpoint roundtrip and inference equivalence. Pilot only; don't evaluate official test or claim final metrics. 
B03: inspect CARLA Light and detector data source metadata/terms; verify actual classes/splits/negative examples before IDs. Choose pilot detector baseline, note generic sign class gap; plan real-world light evaluation.
B04: record environment package versions, device and commands; use RTX GPU only if available, avoid competing SAC run, CPU smoke acceptable.

## C. Shared contracts / API

C01: implement minimal Frame, Detection, SceneState, DrivingController and SupervisorResult validation types per architecture doc; test bbox bounds, score range, unknown, stale/cross-episode, missing metadata and invalid actions. GT not part of public/inference schemas.
C02: FastAPI app health/model status and /predict/sign contract, model loader using B02 checkpoint if available. Missing checkpoint -> 503, never random/fake inference. Test real small checkpoint roundtrip separately from fixture test. No full dashboard required yet; minimal upload client if cheap.
C03: Supervisor unit tests using clearly named synthetic fixtures; no closed-loop claims. Make actor/action adapter pluggable; no need SAC checkpoint in M0.

## Handoff and gate

M0_CORE_READY = shared contracts, actual GTSRB audit and split, real model smoke on GTSRB samples and API behavior verified. If GTSRB access is blocked or only synthetic fixtures were used, core is PARTIAL/BLOCKED, not READY. M1 readiness requires B01/B02 on real data. M0_WORLD_READY = real RGB, native objects, one sign and colored light render, reset + annotation verified. M0_VISION_ONLY_READY = paired color/observation test verified. If parts absent report each independently (PASS/FAIL/BLOCKED/NOT_RUN). M1 can start immediately after data+ML smoke even if World blocked. M5 cannot rely on vision-only claims until gate verified. 

Required handoff: report with commit(s), exact run commands, environment, PASS/FAIL matrix, evidence paths and hashes, blocker and recommended next task; tests with counts. No invented metrics; no full model training, no new SAC, no CI infrastructure expansion. Keep changes small and reviewable.

Write `docs/handoffs/M0_HANDOFF.md` and machine-readable summary under `results/m0/` (without secrets or large artifacts). Include A01–A04, B01–B04, C01–C03 outcomes with evidence paths, core/world/vision-only verdicts, M1 readiness, resource measurements, whether desktop transfer is actually needed, and recommended next action. Push candidate branch only, report exact remote commit and stop for review. Do not auto-merge. Where evidence cannot be published, use local relative path and SHA256; keep raw data and weights out of public GitHub. Do not report a task as PASS when only its code exists.
