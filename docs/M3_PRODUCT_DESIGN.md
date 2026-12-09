# M3 product design — TrafficPerception

## M3-R amendment (2026-12-09)

Preserve functioning M3 layout and actual APIs. Review actual local screenshots before visual change, then improve fine sign/light labels and score semantics, inspector hierarchy, model readiness, recoverable workspace state, bounded exact analyzed-snapshot timeline/replay without new inference, and profile-aware deployment. Snapshot/media timestamps must be truthful; tracking discontinuity explicit. M2-F pending actual integration. No new model training, live world/controller, arbitrary redesign or fake metrics. See docs/tasks/M3_R_PRODUCT_POLISH.md; historic design below retained.
## Goal
Recognition workspace for final Pattern Recognition course, not autonomous driving dashboard first. Vietnamese UI (English technical terms where useful). Design for actual Windows laptop, 1366x768/1920x1080. The user should understand what is input, what is predicted, which model produced it and inspect JSON. Keep three course projects traceable.

## Reference and design decisions
Official CVAT editor (https://docs.cvat.ai/docs/annotation/annotation-editor/), objects sidebar (https://docs.cvat.ai/docs/annotation/annotation-editor/objects-sidebar/) and navigation (https://docs.cvat.ai/docs/annotation/annotation-editor/navbar/) provide useful reference patterns: central image/video canvas, object list, label filtering, seek/play/fit/zoom. FiftyOne App (https://docs.voxel51.com/user_guide/app.html) provides inspection/filterable sample/metadata patterns. Use these interaction concepts, not third-party assets, clones or annotation-editing scope. Own visual identity. 

## Visual system
Neutral light workspace default, dark only if complete and accessible; consistent compact navigation, typography hierarchy, restrained blue/teal accent, subdued borders, no giant gradients or gamified fake KPI, chart color consistent. Use high-contrast colored box + text label, separate fine state red/yellow/green from coarse family colors and use explicit text not color alone. Give canvas largest area. Desktop nav ~200px, top bar ~52px, inspector ~300px collapsible, flexible center. At small viewports collapse nav, inspector becomes panel below or drawer; no hard minimum causing horizontal overflow. Test browser zoom and DPR. Icons with labels or accessible names, visible focus, keyboard interaction. Empty states guide real action; loading and offline states show truthful model readiness. No fake predictions in production or screenshots.

## Information architecture
Overview -> Classification Lab -> Image Lab -> Video Lab -> Simulation (recording source / extension seam) -> Research & Models. Header shows API reachability and actual active profile/device, not manually set "ready." Model profile cannot be changed in browser unless backed by real authorized restart; no fake switch. 
- Classification: mode sign/light, input crop/preview, actual predict, top-k/state & confidence, model info, raw JSON export.
- Image: command bar upload/sample/analyze/fit; main original/annotated image; inspector summary, object list/search/filter and selected ROI/coordinate/score/fine status; collapsible JSON panel. Overlay follows original pixel coordinate transform; hover/click selection synchronized; display-only threshold label. 
- Video: source/player, processed-frame canvas, transport & sampling controls, progress/processed/dropped/source and measured inference FPS, track list, raw frame JSON/export, seek reset. Never show wrong-time boxes. Offline vs live explicit. Camera optional. 
- Simulation: real recorded RGB analyzed using video workflow; no controller or fake telemetry yet. M4 actual world is later. 
- Research: training/data/model flow, >=3 actual experiment comparisons, dataset and cohort scope, charts from hashed receipts, historical model version/selection, laptop runtime separately. "M2-F chưa tích hợp" when absent, not fake result. Evidence includes GTSRB 35-image confirmation, COCO 500, Bosch DEV only, H desktop TestClient. 
- Use sample library only legal small assets, don't pretend sample output is live; require inference action or label saved real result explicitly. Show unknown/not_run/rejected, not fake fine label.
 
## Acceptance journeys
J1 sign/light ROI actual API, J2 full image with selected ROI and raw JSON, J3 empty/invalid upload plus unavailable backend, J4 short video actual frame endpoint, pause/seek/new source and correct frame alignment, J5 research provenance and models page, J6 simulation RGB recording if available, J7 Windows restart and reproducible launch, J8 Project3 executed lightweight notebook links to same selected model. Capture real screenshots and evidence. See TASK-04.
