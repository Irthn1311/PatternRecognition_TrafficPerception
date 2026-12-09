"""Exercise the public demo and frozen model through actual Uvicorn HTTP."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4

import requests

from project1_api.product_catalog import catalog


def probe(port, device, output):
    items = catalog()
    assert Counter(row["kind"] for row in items.values()) == {"image": 14, "sign": 19, "light": 9, "video": 4}
    origin = f"http://127.0.0.1:{port}"
    client = requests.Session()
    client.trust_env = False

    def get(path):
        response = client.get(origin + path, timeout=30)
        response.raise_for_status()
        return response

    registry = get("/models").json()
    assert registry["full_frame"]["device"] == device and registry["full_frame"]["profile"] == "m2f"
    assert all(registry[key]["status"] == "ready" for key in ("full_frame", "sign", "light"))
    listed = get("/demo/samples").json()
    assert {item["id"] for item in listed} == set(items)
    for item in listed:
        expected = items[item["id"]]
        assert hashlib.sha256(get(item["url"]).content).hexdigest() == expected["sha256"]
        assert hashlib.sha256(get(item["thumbnail"]).content).hexdigest() == expected.get("thumbnail_sha256", expected["sha256"])
    research = get("/demo/research").json()
    assert research["final"] and get("/demo/profile-receipt").json()["profile"] == "m2f"
    assert "Swagger" in get("/docs").text
    definition = get("/openapi.json").json()
    responses = {}
    checks = {}
    episode = f"product-demo-{uuid4().hex}"
    metadata = {"episode_id": episode, "frame_id": 0, "reset": True, "strict_session": True,
                "source": "product_demo", "clock_domain": "media", "source_timestamp_s": 0.0}

    def call(path, sample, frame=None):
        source = Path("demo_gallery") / items[sample]["file"]
        data = {"metadata": json.dumps(frame)} if frame is not None else None
        started = time.perf_counter()
        response = client.post(origin + path, data=data,
                               files={"file": (source.name, source.read_bytes(), "image/jpeg")}, timeout=90)
        response.raise_for_status()
        assert response.headers["X-Traffic-Instance"] == registry["instance_id"]
        payload = response.json()
        return {"input": source.as_posix(), "sha256": items[sample]["sha256"], "metadata": frame,
                "wall_ms": round((time.perf_counter() - started) * 1000, 3), "response": payload}

    for path, sample in (("/predict/sign", "sign-14"), ("/predict/light", "light-green-0"),
                         ("/analyze/image", "scene-s03-026"), ("/analyze/frame", "scene-s03-026")):
        assert "multipart/form-data" in definition["paths"][path]["post"]["requestBody"]["content"]
        responses[path] = call(path, sample, metadata if path.endswith("/frame") else None)
    photographs = {key: call("/analyze/image", key) for key in ("photo-saigon-bus", "photo-motorcycle-night")}
    second = call("/analyze/frame", "scene-s03-026", metadata | {"frame_id": 1, "reset": False, "source_timestamp_s": .2})
    one = responses["/analyze/frame"]["response"]
    first_ids = {row["track_id"] for row in one["detections"] if row["track_id"]}
    second_ids = {row["track_id"] for row in second["response"]["detections"] if row["track_id"]}
    assert first_ids and first_ids & second_ids
    assert second["response"]["timing"]["source_timestamp_s"] == .2
    invalid = client.post(origin + "/analyze/image", files={"file": ("broken.jpg", b"invalid", "image/jpeg")}, timeout=30)
    assert invalid.status_code == 422, invalid.text
    checks.update(tracking_reused=len(first_ids & second_ids), malformed_image_status=invalid.status_code,
                  sample_payloads_verified=len(listed), sample_links_verified=2 * len(listed), swagger="PASS")
    report = {"status": "PASS", "transport": "Uvicorn TCP local", "device": device,
              "health": get("/health").json(), "registry": registry, "checks": checks,
              "endpoints": responses, "photographs": photographs, "second_frame": second}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probe(args.port, args.device, args.output)
