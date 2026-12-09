"""Approval anchors for the Windows final-model deployment."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = "f35db13758aa9f4d1b2f3e513110ee202437733a"
FREEZE_COMMIT = "3c3c8a819400a2b34b91437be7f6dc9c26ca5562"
FREEZE = "results/m2f/freeze.json"
FREEZE_SHA256 = "e2f23331376efea7015654340fb6ea79345d0024b5ca59c9078f8a777d553781"


def read_approved_freeze(path=ROOT / FREEZE):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != FREEZE_SHA256:
        raise ValueError("M2-F freeze differs from the approved digest")
    return json.loads(raw)
