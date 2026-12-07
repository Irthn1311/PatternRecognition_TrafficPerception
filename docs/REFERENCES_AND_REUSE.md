# References and selective reuse

These are design references, not results reproduced in this repository. Confirm exact version and license before importing any code or asset; cited work does not establish algorithmic novelty.

- MetaDrive pinned source: https://github.com/metadriverse/metadrive/tree/85e5dadc6c7436d324348f6e3d8f8e680c06b4db (0.4.3). PGTrafficManager spawns S/M/L/XL vehicles; XL uses truck asset. Pedestrian and Cyclist can be spawned in MetaDriveEnv (tests/vis_functionality/vis_pedestrian.py). ScenarioEnv supports other participant replay and light manager. Native light red/yellow may affect LiDAR through InvisibleWall. Release assets separate: https://github.com/metadriverse/metadrive/releases/tag/MetaDrive-0.4.3. Need actual render and asset audit, not just class existence.
- Prior team project: https://github.com/doduyquy/sgu-team-2026-advanced-ai-subject/tree/0b5d27a9326d6d1210e7b1c9319966f4d0a1b817/autonomous-driving-rl — phone_camera.py, FrameMailbox in mobile_server.py, race_imported_assets.py and SAC bundle/encoder are useful references. No license was reported in repo metadata/root at inspection; establish team permission for redistribution. No code/asset copied by this bootstrap. Do not change source repo.
- Autoware https://github.com/autowarefoundation/autoware — modular perception, map-assisted traffic light association, stop line planning.
- Pylot https://github.com/erdos-project/pylot — module boundaries, timestamp/latency and component evaluation.
- TLS-Assist https://github.com/iis-esslingen/TLS-Assist ; https://arxiv.org/abs/2511.14391 — relevance/temporal validation and modular integration with existing agents (different approach from SAC supervisor).
- CARLA https://carla.readthedocs.io/en/0.9.15/tuto_G_getting_started/ and ScenarioRunner https://github.com/carla-simulator/scenario_runner — actors, asset catalogs, scenarios/criteria. Reference only; no dependency on CARLA initially.
- ScenarioNet https://metadriverse.github.io/scenarionet/ — unified scenario representation, not real-image guarantee.
- SimGen https://metadriverse.github.io/simgen/ — multi-sensor data and synthetic scene generation; no diffusion planned.
- ByteTrack https://github.com/ifzhang/ByteTrack — tracking candidate; compare with IoU baseline.
- Safe Reinforcement Learning via Shielding https://doi.org/10.1609/AAAI.V32I1.11797 — motivates action supervision, not proof of our safety.
- Implementation references: https://github.com/PreritSM/Carla_Autonomous_Driving and https://github.com/Micahmichael02/Object-Detection-in-Self-Driving-Vehicles-Using-CARLA-Simulator-and-YOLOv8 — YOLO, ROI, HSV and controller integration; bounding-box distance heuristics and nearest-light logic require care. No benchmark reproduced.

Asset catalog per entry: asset_id, type/taxonomy, origin URL, creator/license, attribution, file SHA, scale/orientation, collision geometry, semantic/instance mapping. No test crop as texture. External weights record training source, version, hash, license. If no license, do not redistribute until permission confirmed; prefer licensed or self-created alternatives.
