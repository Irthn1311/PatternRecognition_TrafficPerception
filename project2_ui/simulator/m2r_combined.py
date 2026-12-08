"""Render a bounded M0 signal sequence and call the refined full-frame API."""
import argparse
import io
import json
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from project2_ui.simulator.world_smoke import (
    HPR, OFFSET, SEED, MetaDriveEnv, RGBCamera, camera_card_pose, capture, changed_pixels, gpu_used,
    light_face, projected_box, write_json,
)


def submit(base_url, rgb, metadata):
    boundary = "traffic-perception-m2r-world"
    with io.BytesIO() as image:
        Image.fromarray(rgb).save(image, format="JPEG", quality=92)
        jpeg = image.getvalue()
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"metadata\"\r\n\r\n"
            f"{json.dumps(metadata)}\r\n--{boundary}\r\n"
            "Content-Disposition: form-data; name=\"file\"; filename=\"frame.jpg\"\r\n"
            "Content-Type: image/jpeg\r\n\r\n").encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()
    req = Request(f"{base_url}/analyze/frame", data=body,
                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urlopen(req, timeout=20) as response:
        return json.load(response)


def sequence(base_url):
    with urlopen(f"{base_url}/models", timeout=10) as response:
        registry = json.load(response)["full_frame"]
    if registry["profile"] != "m2r" or registry["status"] != "ready":
        raise ValueError("The sequence requires the real M2-R profile")
    width, height = 640, 360
    env = MetaDriveEnv({"map":"S", "start_seed":SEED, "num_scenarios":1, "traffic_density":0,
                        "use_render":False, "image_observation":True, "norm_pixel":False,
                        "show_interface":False, "show_logo":False, "show_fps":False,
                        "window_size":(width, height), "sensors":{"rgb_camera":(RGBCamera, width, height)},
                        "vehicle_config":{"image_source":"rgb_camera", "show_navi_mark":False}})
    records, changes = [], []
    start = time.monotonic()
    period = .125
    schedule = ("red", "green", "yellow", "red")
    frame_id = 0
    try:
        env.reset(seed=SEED)
        engine, ego = env.engine, env.agent
        camera = engine.get_sensor("rgb_camera")
        camera.track(ego.origin, OFFSET, HPR)
        renderer = camera.buffer.getGsg().getDriverRenderer()
        previous_rgb = None
        for color in schedule:
            card = light_face(engine.origin, color)
            try:
                camera_card_pose(card, ego, engine, 1.2, 11, 2.5)
                bbox = projected_box(card, camera, engine.render)["bbox_xyxy_px"]
                phase = time.monotonic()
                for slot in range(6):
                    deadline = phase + slot * period
                    now = time.monotonic()
                    frame_id += 1
                    if slot and now >= deadline + period:
                        records.append({"frame_id":frame_id, "dropped_before_capture":True, "color_truth":color})
                        continue
                    if deadline > now:
                        time.sleep(deadline-now)
                    started = time.monotonic()
                    rgb = capture(engine, camera)
                    captured = time.monotonic()
                    if slot == 0 and previous_rgb is not None:
                        changes.append(changed_pixels(previous_rgb, rgb))
                    previous_rgb = rgb
                    result = submit(base_url, rgb, {"episode_id":"m2r-render-smoke", "source":"rgb_camera",
                                                   "frame_id":frame_id, "clock_domain":"host_monotonic",
                                                   "source_timestamp_s":captured, "reset":frame_id == 1})
                    records.append({"frame_id":frame_id, "color_truth":color, "projected_box":bbox,
                                    "render_ms":(captured-started)*1000,
                                    "readback_to_client_ms":(time.monotonic()-captured)*1000,
                                    "timing":result["timing"], "temporal":result["temporal"],
                                    "light_detections":[d for d in result["detections"]
                                                        if d["coarse_class"] == "traffic_light"]})
            finally:
                card.removeNode()
        device_snapshot = gpu_used()
    finally:
        env.close()
    samples = [row for row in records if "readback_to_client_ms" in row]
    assert samples and min(changes) > 10
    ages = [row["readback_to_client_ms"] for row in samples]
    return {"status":"PASS", "scope":"Render-only smoke, one stationary camera; labels recorded after inference.",
            "schedule":list(schedule), "requested_hz":1/period, "renderer":renderer, "frames_sent":len(samples),
            "frames_dropped_before_capture":len(records)-len(samples), "render_changed_pixels":changes,
            "readback_to_client_ms_p50":float(np.quantile(ages,.5)),
            "readback_to_client_ms_p95":float(np.quantile(ages,.95)), "device_snapshot_mib":device_snapshot,
            "stale_responses":sum(row["timing"]["stale_for_fusion"] for row in samples),
            "elapsed_s":time.monotonic()-start, "profile":registry["profile"], "device":registry["device"],
            "records":records}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base_url")
    cli.add_argument("--output", type=Path, default=Path("results/m2r/render_smoke.json"))
    args = cli.parse_args()
    write_json(args.output, sequence(args.base_url))
