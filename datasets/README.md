# Dataset registry — candidates and acquisition audit

No dataset downloaded or verified locally by this commit. Links identify sources, not license clearance. Audit downloaded archive, version/hash, label maps, source groups, counts, splits, license/redistribution and sample images before training.

| Source | Intended use | URL | Status |
|---|---|---|---|
| GTSRB | 43-class sign classification, official held-out test | https://benchmark.ini.rub.de/gtsrb_dataset.html | P0 candidate |
| GTSDB | sign location; inspect coverage and partial annotation | https://benchmark.ini.rub.de/gtsdb_dataset.html | P1 candidate |
| CARLA Traffic Light | cropped simulated light classification prototype | https://zenodo.org/records/20575485 | P1 candidate; verify download and mapping |
| BDD100K | traffic detection; light color attributes if present | https://github.com/bdd100k/bdd100k | P1 candidate |
| Bosch Small Traffic Lights | real light detection/state evaluation | https://zenodo.org/records/12706046 | P1 candidate |
| MetaDrive PerceptionSuite | generated, controlled evaluation; optional train split | https://github.com/metadriverse/metadrive | NOT_GENERATED |
| TT100K | optional additional sign detection | https://cg.cs.tsinghua.edu.cn/traffic-sign/ | P2 |
| VR-TSD | Vietnamese sign candidate | https://github.com/LinhNhat07/VR-TSD-Vietnamese-Traffic-Sign-Recognition | P2; verify labels/license |

Primary: GTSRB, light crop dataset and traffic detector source (BDD/GTSDB), not all archives immediately. Keep real and synthetic domains distinct. Dataset access may require terms/login. COCO pretrained checkpoint not generic sign detector; detector artifacts also need provenance/license audit.

Proposed local layout: datasets/raw/<source>/<version>, datasets/processed/<source>, datasets/manifests/<source>.csv. Manifest fields: dataset/version, relative image path, source group/sequence, split, class ID/label, bbox if present, file hash, annotation source, visibility if available. Freeze split manifest SHA. Record counts per split/class and duplicated/invalid/excluded records. Keep raw/processed out of Git. No secret tokens in notebooks or config. Publish download instructions, license terms and necessary derived artifacts only when permitted.
