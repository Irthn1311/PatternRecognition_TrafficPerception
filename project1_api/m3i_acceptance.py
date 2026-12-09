"""Real Windows API acceptance against pinned models and local golden inputs."""
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from project1_api.final_model import FREEZE, FREEZE_COMMIT, MODEL_SOURCE, ROOT, read_approved_freeze
from project1_api.m3i_benchmark import RUNS, SAMPLES, save, server
from project1_api.m3r_verify import compare
from project1_api.restore_m2f import locked_sources, sha


def publish_registry(name, registry):
    save(name, {key: value for key, value in registry.items() if key != "instance_id"})


def multipart(path):
    return {"file": (path.name, path.read_bytes())}


def f_headers(registry):
    return {"X-Traffic-Instance": registry["instance_id"]}


def collect_f(client, registry, inputs):
    headers = f_headers(registry)
    outputs = {}
    for name, (route, path) in inputs.items():
        response = client.post(route, files=multipart(path), headers=headers)
        assert response.headers["X-Traffic-Instance"] == registry["instance_id"]
        outputs[name] = response.raise_for_status().json()
    return outputs


def f_routes(client, registry, path):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/docs").status_code == 200
    assert "/analyze/frame" in client.get("/openapi.json").raise_for_status().json()["paths"]
    profile = client.get("/demo/profile-receipt").raise_for_status().json()
    assert (profile["commit"], profile["freeze"]["commit"]) == (MODEL_SOURCE, FREEZE_COMMIT)
    assert profile["models"] == {name: row["sha256"] for name, row in registry["full_frame"]["models"].items()}
    research = client.get("/demo/research").raise_for_status().json()
    assert research["final_receipts_status"] == "verified" and research["final"]["dataset"]["train"] == 29400
    assert client.get("/demo/samples").raise_for_status().json()
    assert client.get("/demo/samples/street").content == (SAMPLES / "coco_dev_0.jpg").read_bytes()
    headers = f_headers(registry)
    assert client.post("/analyze/image", files={"file": ("bad.png", b"bad")}, headers=headers).status_code == 422
    assert client.post("/analyze/image", files={"file": ("large.png", b"x" * (5 * 1024**2 + 1))},
                       headers=headers).status_code == 413
    with Image.open(path) as image:
        rotated = io.BytesIO()
        exif = image.getexif()
        exif[274] = 6
        image.save(rotated, format="JPEG", exif=exif)
        expected = image.height, image.width
    result = client.post("/analyze/image", files={"file": ("exif.jpg", rotated.getvalue())},
                         headers=headers).raise_for_status().json()
    assert (result["width"], result["height"]) == expected
    files = multipart(path)
    assert client.post("/analyze/image", files=files, headers={"X-Traffic-Instance": "previous-instance"}).status_code == 409
    strict = {"source": "windows-tcp", "episode_id": uuid4().hex, "strict_session": True, "clock_domain": "media"}

    def frame(i, **updates):
        metadata = strict | {"frame_id": i, "source_timestamp_s": i * .25, "reset": i == 0} | updates
        return client.post("/analyze/frame", files=files, data={"metadata": json.dumps(metadata)}, headers=headers)

    response = frame(1)
    assert response.status_code == 409 and response.headers["X-Traffic-Error"] == "tracking_conflict"
    first = frame(0).raise_for_status().json()
    second = frame(1).raise_for_status().json()
    assert first["frame"]["episode_id"] == second["frame"]["episode_id"]
    assert set(row["track_id"] for row in first["detections"]) & set(row["track_id"] for row in second["detections"])
    assert frame(1).status_code == 409
    assert frame(3, strict_session=False, episode_id=uuid4().hex).status_code == 200
    return second, {"routes": "PASS", "strict_session": "PASS", "legacy_frame": "PASS", "exif": "PASS",
                    "input_limit": "PASS", "instance_guard": "PASS"}


def direct_f(freeze, inputs, outputs):
    import torch
    from torchvision.ops import nms
    from perception_core.contracts import FrameIdentity
    from perception_core.m2f_runtime import build_m2f_engine
    from perception_core.sign import predict_sign
    from perception_core.sign_m1 import load_m1
    from project1_api.app import decode_image

    cap = torch.cuda.get_device_capability(0)
    assert nms(torch.tensor([[0., 0., 2., 2.]], device="cuda"),
               torch.tensor([.9], device="cuda"), .5).cpu().tolist() == [0]
    sign, artifact = load_m1(Path(freeze["models"]["sign"]["path"]))
    stats = artifact["preprocess"]["stats"]
    engine = build_m2f_engine(freeze, "cuda", sign, stats)
    for name, (route, path) in inputs.items():
        image = decode_image(path.read_bytes())
        api = outputs[name]
        if route.startswith("/analyze/"):
            actual, runtime = engine.analyze_with_stats(image, FrameIdentity(
                source="image", episode_id="direct", frame_id=0, captured_monotonic_s=0.))
            compare(api, actual.model_dump(mode="json") | ({"runtime": runtime} if runtime else {}), name)
        elif name == "sign":
            compare(api["predictions"], predict_sign(sign, stats, image, 5), name)
        elif name == "light":
            compare(api["prediction"], engine.light.classify([image])[0], name)
    return {"passed": len(inputs), "cuda_capability": list(cap), "cuda_nms": "PASS",
            "float_tolerance": {"relative": 1e-5, "absolute": 1e-6}}


def cpu_fail_closed(freeze, light_sample):
    freeze_path = ROOT / FREEZE
    invalid = RUNS / "invalid_freeze.json"
    invalid.write_bytes(freeze_path.read_bytes() + b" ")
    results = {}
    for variant, path, status in (("missing_freeze", RUNS / "absent_freeze.json", "missing"),
                                  ("invalid_freeze", invalid, "unavailable")):
        with server("m2f", "cpu", variant, {"TRAFFIC_M2F_FREEZE": str(path)}) as (client, registry, _):
            assert registry["full_frame"]["status"] == status
            for route in ("/predict/sign", "/predict/light", "/analyze/image"):
                assert client.post(route, files=multipart(light_sample)).status_code == 503
            assert client.get("/demo/profile-receipt").json() is None
            results[variant] = {"registry": status, "roi_and_frame": 503}
    with TemporaryDirectory(prefix="negative-", dir=RUNS) as directory:
        root = Path(directory)
        for model in freeze["models"].values():
            target = root / model["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if model["path"] not in {freeze["models"]["general"]["path"], freeze["models"]["sign"]["path"]}:
                os.link(ROOT / model["path"], target)
        general = root / freeze["models"]["general"]["path"]
        for variant, invalid_weight in (("missing_checkpoint", False), ("invalid_checkpoint", True)):
            if invalid_weight:
                general.write_bytes(b"test-only incorrect checkpoint")
            with server("m2f", "cpu", variant, {"TRAFFIC_M2F_FREEZE": str(freeze_path)}, root) as (client, registry, _):
                assert registry["full_frame"]["status"] == "unavailable" and registry["sign"]["status"] == "missing"
                light = registry["light"]
                assert light["model_id"] == freeze["model_versions"][-1] and light["sha256"] == freeze["models"]["light"]["sha256"]
                assert set(light["per_state_thresholds_by_label"]) == {"red", "yellow", "green"}
                assert client.post("/analyze/image", files=multipart(light_sample)).status_code == 503
                assert client.post("/predict/sign", files=multipart(light_sample)).status_code == 503
                output = client.post("/predict/light", files=multipart(light_sample)).raise_for_status().json()
                assert output["model"] == light["model_id"]
                results[variant] = {"full_frame": 503, "sign": 503, "light": 200, "roi_sha256": light["sha256"]}
        sign_path = freeze["models"]["sign"]["path"]
        os.link(ROOT / sign_path, root / sign_path)
        with server("m2f", "cpu", "partial_roi_devices", {"TRAFFIC_M2F_FREEZE": str(freeze_path)}, root) as (client, registry, _):
            assert registry["full_frame"]["status"] == "unavailable"
            assert registry["sign"]["device"] == registry["light"]["device"] == "cpu"
            assert client.post("/predict/sign", files=multipart(ROOT / "project1_api/samples/stop.png")).status_code == 200
            results["partial_roi_devices"] = {"sign": "cpu", "light": "cpu", "runtime": "unavailable"}
    with server("m2f", "cpu", "restart") as (client, registry, _):
        assert registry["full_frame"]["device"] == "cpu" and registry["full_frame"]["status"] == "ready"
        result = client.post("/analyze/image", files=multipart(light_sample)).raise_for_status().json()
        assert result["model_versions"] == freeze["model_versions"]
        results["explicit_cpu"] = {"status": "PASS", "detections": len(result["detections"])}
    return results, registry["instance_id"]


def main():
    freeze, _, summary = locked_sources()
    old = json.loads((ROOT / "runs/m3r/baseline_api.json").read_bytes())
    old_pass = []
    with server("m2h", variant="parity") as (client, registry, _):
        assert registry["full_frame"]["device"] == "cuda" and registry["full_frame"]["status"] == "ready"
        publish_registry("registry_m2h", registry)
        for name, row in old["cases"].items():
            path = ROOT / row["path"]
            assert sha(path.read_bytes()) == row["sha256"]
            value = client.post("/" + row["route"], files=multipart(path), headers=f_headers(registry)).raise_for_status().json()
            compare(row["response"], value, name)
            old_pass.append(name)
    light = ROOT / "runs/m3/demo/light-crop.png"
    inputs = {"sign": ("/predict/sign?top_k=5", ROOT / "project1_api/samples/stop.png"), "light": ("/predict/light", light)}
    inputs.update({path.stem: ("/analyze/image", path) for path in sorted(SAMPLES.glob("*_dev_*"))})
    with server("m2f", variant="acceptance") as (client, registry, _):
        assert registry["full_frame"]["device"] == "cuda" and registry["full_frame"]["models"] == freeze["models"]
        assert registry["full_frame"]["scratch_primary"]
        publish_registry("registry_m2f", registry)
        outputs = collect_f(client, registry, inputs)
        frame, route_checks = f_routes(client, registry, SAMPLES / "coco_dev_0.jpg")
        active = registry["instance_id"]
    negative, cpu_instance = cpu_fail_closed(freeze, light)
    assert active != cpu_instance
    parity = direct_f(freeze, inputs, outputs)
    publish_names = {"sign", "light", "coco_dev_0"}
    receipt = {name: {"endpoint": route, "input": path.relative_to(ROOT).as_posix(), "sha256": sha(path.read_bytes()),
                      "response": outputs[name]} for name, (route, path) in inputs.items() if name in publish_names}
    receipt["frame"] = {"endpoint": "/analyze/frame", "input": receipt["coco_dev_0"]["input"],
                        "sha256": receipt["coco_dev_0"]["sha256"], "response": frame}
    save("api_samples", {"profile": "m2f", "device": "cuda", "requests": receipt})
    save("api_acceptance", {"status": "PASS", "profile": "m2f", "device": "cuda", "f": parity, "h_golden": old_pass,
                            "model_source": MODEL_SOURCE, "freeze_commit": FREEZE_COMMIT, "data_scope": "development only",
                            "routes": route_checks, "failure_modes": negative, "m2f_published_receipts": len(summary["published_receipts"])})
    print("Passed H golden", len(old_pass), "and F direct parity", parity["passed"], flush=True)


if __name__ == "__main__":
    main()
