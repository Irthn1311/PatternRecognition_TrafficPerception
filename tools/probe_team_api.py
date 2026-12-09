"""Check real loopback inference with only the extracted release inputs."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

import requests

from project3_ml.team_handoff import sha


def probe(port, device):
    http = requests.Session()
    http.trust_env = False
    url = f"http://127.0.0.1:{port}"
    registry = http.get(url + "/models", timeout=10).json()
    active = registry["full_frame"]
    assert active["device"] == device and active["profile"] == "m2f" and active["status"] == "ready"
    assert http.get(url + "/docs", timeout=10).ok
    samples = http.get(url + "/demo/samples", timeout=10).json()
    assert {sample["id"] for sample in samples} == {"team-scene", "team-sign", "team-light", "team-recording"}
    assert http.get(url + "/demo/research", timeout=10).json()["final_receipts_status"] == "verified"
    outputs = {}
    for route, relative in (
        ("/predict/sign", "stop-roi.png"), ("/predict/light", "light-roi.png"),
        ("/analyze/image", "mixed.jpg"), ("/analyze/frame", "mixed.jpg"),
    ):
        data = (Path("team_samples") / relative).read_bytes()
        extra = {"metadata": json.dumps({"episode_id": uuid4().hex, "source": "recording", "frame_id": 0,
                                         "reset": True, "strict_session": True, "clock_domain": "media",
                                         "source_timestamp_s": 0.})} if route.endswith("/frame") else {}
        response = http.post(url + route, files={"file": (relative, data)}, data=extra,
                             headers={"X-Traffic-Instance": registry["instance_id"]}, timeout=90)
        response.raise_for_status()
        assert response.headers["x-traffic-instance"] == registry["instance_id"]
        body = response.json()
        if route.startswith("/analyze/"):
            assert body["model_versions"] == active["model_versions"]
            assert (body["width"], body["height"]) == (640, 360)
        outputs[route] = {"input": f"team_samples/{relative}", "sha256": sha(data), "response": body}
    return {"status": "PASS", "device": device, "profile": "m2f", "instance": registry["instance_id"], "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("device", choices=("cpu", "cuda"))
    params = parser.parse_args()
    receipt = Path(f"runs/m4handoff/api-{params.device}.json")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open("x", encoding="utf-8") as output:
        json.dump(probe(params.port, params.device), output, indent=2)
