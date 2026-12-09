"""Record a short, RGB-only sample using the existing M0 MetaDrive camera setup."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

from PIL import Image

from project2_ui.simulator.world_smoke import (
    HPR, OFFSET, SEED, MetaDriveEnv, RGBCamera, camera_card_pose, capture,
    gpu_used, light_face, spawn_actor, stop_sign,
)


def cuda_probe(port, frame, width, height):
    origin = f"http://127.0.0.1:{port}"
    with urlopen(origin + "/models", timeout=10) as response:
        registry = json.load(response)["full_frame"]
    if (registry["profile"], registry["device"], registry["status"]) != ("m2h", "cuda", "ready"):
        raise RuntimeError("The loopback API must be ready with the M2-H CUDA profile.")
    stream = BytesIO()
    Image.frombytes("RGB", (width, height), frame).save(stream, format="JPEG")
    body = (b'--rgb-m3\r\nContent-Disposition: form-data; name="file"; filename="frame.jpg"\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + stream.getvalue() + b'\r\n--rgb-m3--\r\n')
    request = Request(origin + "/analyze/image", data=body,
                      headers={"Content-Type": "multipart/form-data; boundary=rgb-m3"})
    start = time.perf_counter()
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    if result["status"] != "ok" or (result["width"], result["height"]) != (width, height):
        raise RuntimeError("Unexpected RGB inference response.")
    return {"http_ms": (time.perf_counter() - start) * 1000, "detections": len(result["detections"]),
            "device_snapshot_mib": gpu_used()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-api-port", type=int, help="Measure concurrent rendering and the loopback M2-H CUDA API")
    port = parser.parse_args().probe_api_port
    root = Path(__file__).resolve().parents[2]
    output = root / "runs/m3/demo/simulator.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    if port is None and output.exists():
        raise FileExistsError(output)
    width, height, frames, fps = 640, 360, 32, 10
    env = MetaDriveEnv({
        "map": "S", "start_seed": SEED, "num_scenarios": 1, "traffic_density": 0,
        "use_render": False, "image_observation": True, "norm_pixel": False,
        "show_interface": False, "show_logo": False, "show_fps": False, "window_size": (width, height),
        "sensors": {"rgb_camera": (RGBCamera, width, height)},
        "vehicle_config": {"image_source": "rgb_camera", "show_navi_mark": False},
    })
    start = time.perf_counter()
    snapshots = [gpu_used()]
    probes = []
    try:
        env.reset(seed=SEED)
        engine, ego = env.engine, env.agent
        camera = engine.get_sensor("rgb_camera")
        camera.track(ego.origin, OFFSET, HPR)
        sign = stop_sign(engine.origin)
        camera_card_pose(sign, ego, engine, -2.1, 12, 1.7)
        signal = light_face(engine.origin, "red")
        camera_card_pose(signal, ego, engine, 2.1, 14, 2.3)
        spawn_actor(env, "car", 1.0, "m3-recording")
        rgb = []
        for i in range(frames):
            if i == frames // 2:
                signal.removeNode()
                signal = light_face(engine.origin, "green")
                camera_card_pose(signal, ego, engine, 2.1, 13, 2.3)
            rgb.append(capture(engine, camera).tobytes())
            if port is not None and i % 8 == 0:
                probes.append(cuda_probe(port, rgb[-1], width, height))
            _, _, done, truncated, _ = env.step([0., .16])
            if done or truncated:
                raise RuntimeError("Simulation ended before capture completed")
        renderer = camera.buffer.getGsg().getDriverRenderer()
        snapshots.append(gpu_used())
    finally:
        env.close()
    assert len(set(rgb)) > frames // 2
    if port is not None:
        receipt = {"status": "PASS", "renderer": renderer, "size_wh": [width, height], "frames": frames,
                   "elapsed_s": time.perf_counter() - start, "device_snapshots_mib": snapshots,
                   "profile": "m2h", "device": "cuda", "inference_requests": probes,
                   "scope": "Offscreen renderer remained initialized during four sequential TCP image calls."}
        path = root / "results/m3/simulator_concurrency.json"
        path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(receipt)
        return
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
                    "-pixel_format", "rgb24", "-video_size", f"{width}x{height}", "-framerate", str(fps),
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)],
                   input=b"".join(rgb), check=True)
    receipt = {"status": "PASS", "renderer": renderer, "size_wh": [width, height],
               "frames": frames, "encoded_fps": fps, "capture_wall_s": time.perf_counter() - start,
               "device_snapshots_mib": snapshots, "seed": SEED, "pixel_input": "MetaDrive RGB readback only",
               "path": output.relative_to(root).as_posix(), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
    path = root / "results/m3/simulator_recording.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(receipt)


if __name__ == "__main__":
    main()
