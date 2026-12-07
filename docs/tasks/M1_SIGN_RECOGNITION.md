# M1 — Sign recognition core

Starts after B01/B02 audited manifest and loader smoke; independent of simulator/SAC. Objective: meet >=3 model experiment requirement on the same sign classification problem.

1. Freeze data split by sign track, source manifest hash, train-only statistics and class mapping. Keep official test inaccessible to tuning.
2. Implement E1 baseline CNN and E2 same architecture plus label-preserving augmentation; E3 residual CNN plus identical E2 augmentation. E0 HOG+linear SVM if resources. Use same splits/seeds and comparable budget, document capacity differences. Pilot config in protocol, revise only on val then freeze. No left/right flip with unchanged labels.
3. Train E1–E3; target seeds 42/43/44 if feasible. Capture run configs, seed, learning curves, metrics and environment. Report individual runs and mean/sample SD when repeated. No synthetic numbers. Select using validation macro-F1 and declared tie-breaker; test only after freeze. 
4. Export selected inference artifact with architecture version, class map, preprocessing, weights hash and source config; load in core and API, checkpoint roundtrip consistency. Keep large weights outside repo with permitted link and checksum.
5. Notebook(s) with data analysis, training method, actual comparison and plots; share module with CLI. Include confusion matrix, per-class recall, errors, inference latency with warmup/device and parameter count. 
6. Report limitations (domain, classes, split, compute, errors). Distinguish ROI classification from detector end-to-end. Do not claim M1 measures full-scene recognition or vehicle safety.

Acceptance: real dataset split audit, three completed experiments with fair comparison, selected checkpoint and test results, notebook reproducible without copying raw code/results into Word, API inference smoke. If training blocked, report partial and evidence. No wait on simulator or SAC. 
