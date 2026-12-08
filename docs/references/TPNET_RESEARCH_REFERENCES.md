# TPNet research references and source notes

Working design built from established principles, not a claim of novelty. Read original papers and implement the required mechanisms in own PyTorch code; do not import external pretrained detector as primary. 
- He et al., Deep Residual Learning for Image Recognition: https://arxiv.org/abs/1512.03385
- Lin et al., Feature Pyramid Networks for Object Detection: https://arxiv.org/abs/1612.03144
- Zhou et al., Objects as Points (CenterNet): https://arxiv.org/abs/1904.07850
- Tian et al., FCOS: https://arxiv.org/abs/1904.01355
- Zhang et al., Bridging the Gap Between Anchor-based and Anchor-free Detection via Adaptive Training Sample Selection (ATSS): https://arxiv.org/abs/1912.02424
- Lin et al., Focal Loss for Dense Object Detection: https://arxiv.org/abs/1708.02002
- Rezatofighi et al., Generalized Intersection over Union: https://arxiv.org/abs/1902.09630
- Wu and He, Group Normalization: https://arxiv.org/abs/1803.08494
- He et al., Rethinking ImageNet Pre-training: https://arxiv.org/abs/1811.08883
- BDD100K official download https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst and documented ETH endpoint https://dl.cv.ethz.ch/bdd100k/data/ (access not yet verified from new machine).
- Bosch Small Traffic Lights https://zenodo.org/records/12706046 (verify exact source/terms); GTSDB/GTSRB https://github.com/houbensebastian/GermanTrafficSignBenchmarks; COCO https://cocodataset.org/
- PyTorch version compatibility: https://pytorch.org/get-started/previous-versions/
- Existing pretrained external reference D0 Faster R-CNN MobileNetV3 FPN or SSDLite, and old M2-R CenterSign/Light with pretrained backbone. Optional YOLO/RF-DETR external comparisons if license permits; no external learned weights in TPNet primary experiments. Published benchmark numbers not substitutes for same-cohort local comparisons.

Hypotheses: multilevel predictions, short-side-aware level selection, coverage-first assignment with multiple positives, and resolution/data/capacity improve traffic detection. Each mechanism has existing related work; do not claim novelty merely because a particular combination is implemented. Separate theoretical consistency, implementation feasibility, measured quality/cost and scientific novelty.
