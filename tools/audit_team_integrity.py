"""Check frozen models, historical blobs and indexed research evidence."""

import json
import subprocess
from pathlib import Path

from project1_api.restore_m2f import locked_sources
from project3_ml.team_handoff import sha

BASE = "95e018ff0347d2bc920fc964f4c3ac637829eb31"
STAGES = ("m0", "m1", "m2", "m2r", "m2h", "m2f", "m3", "m3r", "m3i", "m4")


def audit():
    freeze, frozen_sources, _ = locked_sources()
    checkpoints = {}
    for model in freeze["models"].values():
        name = model["path"]
        raw = Path(name).read_bytes()
        assert sha(raw) == model["sha256"]
        checkpoints[name] = {"sha256": sha(raw), "bytes": len(raw)}
    protected = [f"results/{stage}" for stage in STAGES] + list(frozen_sources)
    old_notebooks = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", BASE, "project3_ml/notebooks"],
                                            text=True).splitlines()
    assert not subprocess.check_output(["git", "diff", "--name-only", BASE, "--", *protected, *old_notebooks])
    counts = {}
    for stage in STAGES:
        summary_path = Path("results") / stage / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_bytes())
        for key in ("sha256_index", "published_receipts", "evidence_files", "artifacts"):
            indexed = summary.get(key)
            if not isinstance(indexed, dict):
                continue
            for name, expected in indexed.items():
                if not isinstance(expected, dict) or "sha256" not in expected:
                    continue
                local = Path(name)
                if not local.is_file():
                    local = summary_path.parent / name
                if not local.is_file():
                    if stage in {"m3i", "m4", "m2f", "m2h"}:
                        raise FileNotFoundError(str(local))
                    continue
                actual = local.read_bytes()
                hashed = expected["sha256"]
                if sha(actual) != hashed:
                    reference = subprocess.check_output(["git", "show", BASE + ":" + local.as_posix()])
                    if sha(reference) != hashed or actual.replace(b"\r\n", b"\n") != reference.replace(b"\r\n", b"\n"):
                        raise ValueError(f"Historical index differs: {name}")
                counts[stage] = counts.get(stage, 0) + 1
    refs = dict(line.split("\t")[::-1] for line in
                subprocess.check_output(["git", "ls-remote", "--heads", "origin"], text=True).splitlines())
    refs.pop("refs/heads/feat/m4-final-handoff")
    for name, expected in {
        "main": "4e1286030cabd57be61db4a60ddcf301945e9d88",
        "feat/m4-live-traffic-perception": BASE,
        "feat/m3-i-final-model-integration": "de999c010fedfb5cd253f0d94511708b8875ede5",
        "feat/m2-f-final-model": "f35db13758aa9f4d1b2f3e513110ee202437733a",
    }.items():
        assert refs["refs/heads/" + name] == expected
    return {"status": "PASS", "base": BASE, "checkpoints": checkpoints, "frozen_sources_and_config": frozen_sources,
            "historical_receipts_verified": counts, "historical_notebooks_verified": len(old_notebooks),
            "protected_remote_heads": refs}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
