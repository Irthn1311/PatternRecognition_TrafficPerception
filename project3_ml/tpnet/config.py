"""TPNet model, ontology, and training configurations."""
from dataclasses import dataclass, asdict

COARSE_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic_sign",
    "traffic_light",
)
CLASS_TO_ID = {name: i for i, name in enumerate(COARSE_CLASSES)}
GENERAL_SIX = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
STRIDES = (4, 8, 16, 32)
LEVEL_NAMES = ("P2", "P3", "P4", "P5")

# ImageNet-free neutral default stats; overwritten by train-split stats in training configs.
DEFAULT_NORM = {"mean": [0.45, 0.45, 0.45], "std": [0.25, 0.25, 0.25]}


@dataclass(frozen=True)
class TPNetConfig:
    variant: str = "tpnet-s"
    stem_channels: int = 24
    stage_channels: tuple[int, int, int, int] = (32, 64, 128, 192)
    stage_blocks: tuple[int, int, int, int] = (1, 2, 2, 2)
    fpn_channels: int = 64
    head_depth: int = 2
    num_classes: int = len(COARSE_CLASSES)
    max_gn_groups: int = 8
    active_levels: tuple[int, ...] = (0, 1, 2, 3)  # (0,) for T0 P2-only, (0,1,2,3) for P2-P5
    prior_prob: float = 0.01

    def to_dict(self) -> dict:
        return asdict(self)


TPNET_S = TPNetConfig(
    variant="tpnet-s",
    stem_channels=24,
    stage_channels=(32, 64, 128, 192),
    stage_blocks=(1, 2, 2, 2),
    fpn_channels=64,
    head_depth=2,
    active_levels=(0, 1, 2, 3),
)

TPNET_S_P2 = TPNetConfig(
    variant="tpnet-s-p2",
    stem_channels=24,
    stage_channels=(32, 64, 128, 192),
    stage_blocks=(1, 2, 2, 2),
    fpn_channels=64,
    head_depth=2,
    active_levels=(0,),
)

TPNET_M = TPNetConfig(
    variant="tpnet-m",
    stem_channels=32,
    stage_channels=(48, 96, 192, 256),
    stage_blocks=(2, 2, 3, 2),
    fpn_channels=96,
    head_depth=2,
    active_levels=(0, 1, 2, 3),
)
