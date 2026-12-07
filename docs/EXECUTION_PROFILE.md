# Execution profile — Laptop first, desktop fallback

Approved direction: develop on the laptop now; move only resource-limited workloads to the desktop when justified by measurements. Both machines use the same repository, dataset manifests, model contracts and experiment protocol. Hardware specifications are user-provided, not runtime-verified.

| Profile | CPU | RAM | GPU | Role |
|---|---|---|---|---|
| LAPTOP_3050TI | i7-12700H | 16 GB | RTX 3050 Ti Laptop, 4 GB VRAM | Default development, data audit, compact CNN training, API, MetaDrive smoke and demo optimization |
| DESKTOP_5060TI | i5-14600KF | 32 GB | RTX 5060 Ti, 16 GB VRAM | Available fallback for measured VRAM/RAM/throughput bottlenecks, heavier detector training, larger-scale rendering |

Laptop reported storage: 203 GB free of 477 GB. Verify current free space on the target volume before downloads. Do not publish device IDs, product IDs, serials, private absolute paths, tokens or personal host identifiers.

## Resource policy

- Start on the laptop; do not assume driver, Python, CUDA or existing env compatibility. Inspect read-only first: Git status/remote, Python/Conda, nvidia-smi, torch CUDA availability and versions, disk space. Use an isolated project env; preserve other project environments and existing SAC jobs. Prefer Windows native where it works. Pin a verified dependency set; separate ML and simulator environments if needed. Do not install global drivers or reset other environments without authorization.
- GPU-intensive jobs sequential by default. CPU tasks can overlap only within measured RAM/CPU/thermal headroom. Check for other GPU jobs, do not terminate them. M0 requires only bounded smoke workloads, not complete training or detector fine-tuning.
- Initial CNN inputs sign 64x64, light H64xW32 after audit. Begin batch 32, workers 0 or 2 on Windows, measure; tune up to 64/128 if fit. AMP only after FP32 correctness smoke. Detector later: nano baseline, batch 1 inference; fine-tune pilot batch 2-4 and 640 input if viable. Avoid reducing resolution prematurely for small signs/lights. No assumed throughput targets as achieved metrics.
- MetaDrive smoke: one front RGB camera, 640x360 first, 960x540 second if feasible, small scene, native engine. Benchmark render-only, inference-only and combined separately when model available. Measure wall FPS, simulation steps/s, frame age, peak GPU allocated/reserved and device-wide memory (when available), process RAM, errors. Do not conflate sim time and wall time. CPU inference is a valid fallback if it meets the actual demo needs.
- Download GTSRB first and audit light/detector sources. Only acquire archives required by active task and permitted terms. BDD100K images/annotations if selected, not the full videos. Preflight download plus extraction space. Suggested laptop reserve >=50 GB unless user approves otherwise; do not remove unrelated files to create space. Keep raw datasets, weights and large artifacts local.
- A hardware transfer is justified by reproducible OOM, measured unacceptable throughput/latency, thermal instability, persistent RAM/disk constraints, or a workload known from measured pilot to exceed the available budget. First try bounded batch/worker adjustments, AMP if valid, gradient accumulation, task scheduling and profile-specific configuration without silently degrading the scientific task. Do not wait indefinitely or migrate everything.
- Migration receipt: reason, laptop measurements and exact failed command, commit, dataset manifest/hash, split, run/config/seed, dependency lock/device compatibility, checkpoint path/SHA256, optimizer/scheduler/RNG state when resuming. Transfer locally using user-approved means; never upload private artifacts or credentials to public GitHub. Verify hashes on destination. Resume from epoch/checkpoint boundary where supported; if exact resume impossible, label new run. Do not mix hardware for latency comparisons; do not claim bitwise reproducibility across GPUs. No direct access to desktop from Codex unless explicitly available/authorized.
- Return compact inference bundle to laptop after heavy training and test laptop demo independently. Desktop performance does not certify laptop realtime performance.

## M0 execution budget

Priority 1: local env and shared schema; acquire/audit GTSRB; real small forward/backward, tiny overfit, checkpoint/API smoke. Priority 2: real RGB and scene actor/light/annotation smoke, including vision-only check. Priority 3: audit light/detector sources, optional extras. Independent work can continue when a component blocks. Do not inflate M0 into M1/M2 or build full UI, large dataset generator, SAC training, WebRTC, Docker stack or CI platform. A code-only success does not prove runtime success.

If an external resource is blocked, record the cause, safe attempted alternatives and reproducible next step; fixtures may test contract only. Do not claim real dataset/model/scene evidence. Escalate only destructive operations, credentials/access approvals, material scope changes, or genuine resource limits. Do not require routine approvals for normal local implementation and testing.
