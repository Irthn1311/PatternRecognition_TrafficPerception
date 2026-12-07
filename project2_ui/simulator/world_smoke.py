"""Run the M0 Traffic World checks against real Panda3D RGB and Bullet LiDAR."""
import argparse
import hashlib
import io
import itertools
import json
import math
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import psutil
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.component.static_object.traffic_object import TrafficBarrier, TrafficCone
from metadrive.component.traffic_light.base_traffic_light import BaseTrafficLight
from metadrive.component.traffic_participants.cyclist import Cyclist
from metadrive.component.traffic_participants.pedestrian import Pedestrian
from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle, XLVehicle
from metadrive.engine.asset_loader import AssetLoader
from metadrive.engine.engine_utils import engine_initialized
from metadrive.obs.state_obs import StateObservation
from panda3d.core import CardMaker, Filename, Point2, Point3, Texture
from PIL import Image, ImageDraw

PIN = "85e5dadc6c7436d324348f6e3d8f8e680c06b4db"
COLORS = {"red": "#ff0000", "yellow": "#ffdc00", "green": "#00ff00"}
OFFSET = (0, 0.10, 1.35)
HPR = (0, -6, 0)
SEED = 42

ACTORS = {
    "car": (TrafficDefaultVehicle, 13, -2.6, 3),
    "truck": (XLVehicle, 19, 2.6, 3),
    "pedestrian": (Pedestrian, 10, 2.25, 1.2),
    "cyclist": (Cyclist, 13, 2.8, 2.0),
    "cone": (TrafficCone, 8, -1.8, 0),
    "barrier": (TrafficBarrier, 11, 1.9, 0),
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def gpu_used():
    try:
        return [int(line.strip()) for line in subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=4).splitlines()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def capture(engine, camera):
    # Render on the existing graphics context with physics held fixed.
    engine.graphicsEngine.renderFrame()
    engine.graphicsEngine.renderFrame()
    rgb = np.ascontiguousarray(camera.perceive(to_float=False)[..., ::-1])
    if rgb.dtype != np.uint8 or rgb.shape != (camera.BUFFER_H, camera.BUFFER_W, 3) or rgb.std() < 5:
        raise RuntimeError(f"Invalid RGB capture: shape={rgb.shape}, std={rgb.std()}")
    return rgb


def changed_pixels(a, b):
    return int(np.count_nonzero(np.max(np.abs(a.astype(np.int16) - b), axis=2) > 8))


def projected_box(node, camera, scene):
    bounds = node.getTightBounds(scene)
    if bounds is None:
        return None
    points = []
    width, height = camera.BUFFER_W, camera.BUFFER_H
    for corner in itertools.product(*zip(*bounds)):
        point = camera.cam.getRelativePoint(scene, Point3(*corner))
        if point.y <= camera.lens.getNear():
            return None  # this smoke does not annotate near-plane intersections
        ndc = Point2()
        camera.lens.project(point, ndc)
        points.append(((ndc.x + 1) * width / 2, (1 - ndc.y) * height / 2))
    x, y = zip(*points)
    raw = [math.floor(min(x)), math.floor(min(y)), math.ceil(max(x)), math.ceil(max(y))]
    clipped = [max(0, raw[0]), max(0, raw[1]), min(width, raw[2]), min(height, raw[3])]
    if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
        return None
    return {"bbox_xyxy_px": clipped, "unclipped_xyxy_px": raw, "clipped": clipped != raw}


def make_card(parent, name, image, width, height):
    maker = CardMaker(name)
    maker.setFrame(-width / 2, width / 2, -height / 2, height / 2)
    node = parent.attachNewNode(maker.generate())
    texture = Texture(name)
    texture.setup2dTexture(image.width, image.height, Texture.TUnsignedByte, Texture.FRgba8)
    texture.setRamImageAs(image.convert("RGBA").transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes(), "RGBA")
    node.setTexture(texture, 1)
    node.setLightOff(1)
    node.setShaderOff(1)
    node.setTwoSided(True)
    if image.mode == "RGBA":
        node.setTransparency(True)
    return node


def stop_sign(parent):
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    polygon = [(128 + 120 * math.cos(math.pi / 8 + i * math.pi / 4),
                128 + 120 * math.sin(math.pi / 8 + i * math.pi / 4)) for i in range(8)]
    draw.polygon(polygon, fill="#b40008", outline="#ffffff", width=7)
    from PIL import ImageFont
    draw.text((128, 128), "STOP", anchor="mm", fill="white", font=ImageFont.load_default(size=55))
    return make_card(parent, "stop_sign", image, 1.1, 1.1)


def light_face(parent, color):
    image = Image.new("RGB", (80, 228), "#171717")
    draw = ImageDraw.Draw(image)
    for index, (name, rgb) in enumerate(COLORS.items()):
        y = 12 + index * 74
        draw.ellipse((10, y, 70, y + 60), fill=rgb if name == color else "#383838")
    return make_card(parent, "vision_light", image, .64, 1.82)


def camera_card_pose(node, ego, engine, x, y, z):
    node.reparentTo(ego.origin)
    node.setPos(x, y, z)
    node.setHpr(0, 0, 0)
    node.wrtReparentTo(engine.origin)


def snapshot(env):
    ego = env.agent
    engine = env.engine
    lidar = engine.get_sensor("lidar")
    rays, objects = lidar.perceive(ego, engine.physics_world.dynamic_world, 120, 50)
    return {
        "state": StateObservation(env.config).observe(ego).tolist(),
        "lidar": list(map(float, rays)),
        "structured_actor_context": sorted(
            (actor.id, type(actor).__name__, list(map(float, actor.position)),
             list(map(float, actor.velocity))) for actor in lidar.get_surrounding_vehicles(objects)
        ),
    }


def save_frame(path, rgb, annotation=None):
    image = Image.fromarray(rgb)
    image.save(path)
    if annotation:
        draw = ImageDraw.Draw(image)
        x1, y1, x2, y2 = annotation["bbox_xyxy_px"]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline="#00ffff", width=2)
        draw.text((x1, max(0, y1 - 15)), annotation["label"], fill="white",
                  stroke_width=2, stroke_fill="black")
        image.save(path.with_name(path.stem + "_overlay.png"))


def spawn_actor(env, label, speed, episode_id):
    actor_class, distance, lateral, _ = ACTORS[label]
    ego = env.agent
    lane = ego.lane
    longitudinal, lateral_ego = lane.local_coordinates(ego.position)
    position = lane.position(longitudinal + distance, lateral_ego + lateral)
    heading = lane.heading_theta_at(longitudinal + distance)
    params = {"name": f"{episode_id}-{label}", "random_seed": SEED}
    if label in ("car", "truck"):
        params["vehicle_config"] = {
            **env.config["vehicle_config"], "spawn_position_heading": (position, heading),
            "enable_reverse": False, "navigation_module": None, "show_navi_mark": False,
        }
    else:
        params.update(position=position, heading_theta=heading)
        if not speed:
            params["static"] = True
    actor = env.engine.spawn_object(actor_class, force_spawn=True, **params)
    if speed:
        actor.set_velocity((math.cos(heading), math.sin(heading)), speed)
    return actor


def profile_combined(engine, camera, api_port):
    endpoint = f"http://127.0.0.1:{api_port}"
    with urlopen(f"{endpoint}/models", timeout=10) as response:
        model = json.load(response)["sign"]
    if model["status"] != "ready":
        raise RuntimeError("Sign model is unavailable in the local API")
    boundary = "TrafficPerceptionM0FixedCrop"
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    prefix = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"crop.png\""
              "\r\nContent-Type: image/png\r\n\r\n").encode("ascii")
    suffix = f"\r\n--{boundary}--\r\n".encode("ascii")
    width, height = camera.BUFFER_W, camera.BUFFER_H
    # Fixed benchmark crop. No object labels or projected boxes enter the model.
    left, top = width // 4 - 48, height // 3 - 48
    timings = []
    for iteration in range(30):
        started = time.perf_counter()
        rgb = capture(engine, camera)
        captured = time.perf_counter()
        roi = Image.fromarray(rgb[top:top + 96, left:left + 96])
        with io.BytesIO() as png:
            roi.save(png, format="PNG")
            data = prefix + png.getvalue() + suffix
        request = Request(f"{endpoint}/predict/sign?top_k=1", data=data, headers=headers)
        with urlopen(request, timeout=10) as response:
            prediction = json.load(response)
        if prediction["sha256"] != model["sha256"] or len(prediction["predictions"]) != 1:
            raise RuntimeError("Unexpected model version or prediction response")
        completed = time.perf_counter()
        if iteration >= 10:
            timings.append((completed - started, completed - captured))
    totals, ages = np.asarray(timings).T
    return {"warmup": 10, "samples": len(timings), "classifier_device": "cpu",
            "checkpoint_sha256": model["sha256"], "combined_fps": float(1 / totals.mean()),
            "capture_to_result_ms_p50": float(np.quantile(ages, .5) * 1000),
            "capture_to_result_ms_p95": float(np.quantile(ages, .95) * 1000),
            "definition": "Render/readback + fixed ROI PNG + loopback HTTP SignCNN. Age starts after RGB readback."}


def run(output, width, height, sign_api_port=None):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "scene_manifest.json", {
        "id": "m0-procedural-straight", "split": "smoke", "map": "S",
        "geometry_seed": SEED, "actor_seed": SEED, "route": "default ego lane, initially stationary",
        "conditions": "daylight, no procedural background traffic, individual actor cases",
        "camera": {"offset_m": OFFSET, "hpr_deg": HPR, "width": width, "height": height},
        "actors": {name: {"api": cls.__name__, "longitudinal_offset_m": distance,
                          "lateral_offset_m": lateral, "initial_speed_mps": speed}
                   for name, (cls, distance, lateral, speed) in ACTORS.items()},
        "signal_schedule": list(COLORS), "signal_comparison": "physics paused between colors",
        "criteria": "nonblank RGB, visible projected actors, movement/collision, equal render-only controller input",
    })
    began = time.perf_counter()
    env = MetaDriveEnv({
        "map": "S", "start_seed": SEED, "num_scenarios": 1, "traffic_density": 0,
        "use_render": False, "image_observation": True, "norm_pixel": False,
        "show_interface": False, "show_logo": False, "show_fps": False, "window_size": (width, height),
        "sensors": {"rgb_camera": (RGBCamera, width, height)},
        "vehicle_config": {"image_source": "rgb_camera", "show_navi_mark": False,
                           "lidar": {"num_lasers": 120, "distance": 50, "num_others": 2}},
    })
    results = {"pin": PIN, "python": platform.python_version(), "panda3d": version("panda3d"),
               "metadrive": version("metadrive-simulator"), "gpu_device_mib_before": gpu_used(),
               "actors": {}, "episodes": [], "errors": {}}
    annotations = []
    try:
        for episode in range(3):
            env.reset(seed=SEED)
            engine, ego = env.engine, env.agent
            camera = engine.get_sensor("rgb_camera")
            camera.track(ego.origin, OFFSET, HPR)
            episode_id = f"m0-world-{episode}"
            baseline = capture(engine, camera)
            gsg = camera.buffer.getGsg()
            camera_count = engine.render.findAllMatches("**/+Camera").getNumPaths()
            fingerprint = [camera_count, len(engine.sensors), engine.graphicsEngine.getNumWindows()]
            existing = set(engine.get_objects())
            results["episodes"].append({"episode_id": episode_id, "frame_id": 0, "object_count": len(existing),
                                        "camera_sensor_window_counts": fingerprint,
                                        "camera_parent_is_current_ego": camera.cam.getParent() == ego.origin})
            save_frame(output / f"{episode_id}.png", baseline)
            if episode:
                continue
            asset_version_path = Filename(AssetLoader.file_path("version.txt")).toOsSpecific()
            results.update(asset_version=Path(asset_version_path).read_text().strip(),
                           graphics={"vendor": gsg.getDriverVendor(), "renderer": gsg.getDriverRenderer(),
                                     "version": gsg.getDriverVersion()},
                           rgb={"shape": list(baseline.shape), "dtype": str(baseline.dtype),
                                "std": float(baseline.std()), "offset": OFFSET, "hpr": HPR,
                                "rgb_conversion": "Panda screenshot BGR bottom-up; MetaDrive flips height; caller reverses BGR"})
            frame_id = 1
            for label, (_, _, _, speed) in ACTORS.items():
                actor = None
                try:
                    actor = spawn_actor(env, label, speed, episode_id)
                    with_actor = capture(engine, camera)
                    box = projected_box(actor.origin, camera, engine.render)
                    actor.origin.hide()
                    without_actor = capture(engine, camera)
                    actor.origin.show()
                    visible_pixels = changed_pixels(with_actor, without_actor)
                    assert box and visible_pixels > 10
                    box.update(label=label, instance_id=actor.id, episode_id=episode_id, frame_id=frame_id,
                               changed_pixels_on_hide=visible_pixels)
                    annotations.append(box)
                    save_frame(output / f"{label}.png", with_actor, box)
                    frame_id += 1
                    before = np.array(actor.position)
                    engine.physics_world.dynamic_world.doPhysics(0.1, 10, 0.01)
                    displacement = float(np.linalg.norm(np.array(actor.position) - before))
                    shapes = actor.body.getNumShapes()
                    assert shapes > 0 and (displacement > 0.02 if speed else displacement < 0.02)
                    results["actors"][label] = {"status": "PASS", "displacement_m": displacement,
                                                "velocity_command_mps": speed, "collision_shapes": shapes,
                                                "visible_pixels": visible_pixels}
                except Exception as exc:
                    results["actors"][label] = {"status": "FAIL", "error": repr(exc)}
                finally:
                    engine.clear_objects(list(set(engine.get_objects()) - existing), force_destroy=True)
            stop = stop_sign(engine.origin)
            camera_card_pose(stop, ego, engine, -2.5, 8, 1.5)
            try:
                rgb = capture(engine, camera)
                box = projected_box(stop, camera, engine.render)
                stop.hide()
                pixels = changed_pixels(rgb, capture(engine, camera))
                assert box and pixels > 10
                box.update(label="stop_sign", instance_id=f"{episode_id}-stop", episode_id=episode_id,
                           frame_id=frame_id, changed_pixels_on_hide=pixels)
                annotations.append(box)
                save_frame(output / "stop_sign.png", rgb, box)
                results["actors"]["stop_sign"] = {"status": "PASS", "visible_pixels": pixels, "collision_shapes": 0}
                frame_id += 1
                stop.show()
                for lateral_offset in np.linspace(-3, -10, 29):
                    camera_card_pose(stop, ego, engine, float(lateral_offset), 8, 1.5)
                    edge = projected_box(stop, camera, engine.render)
                    if edge and edge["clipped"] and edge["bbox_xyxy_px"][2] > 5:
                        break
                assert edge and edge["clipped"]
                edge_rgb = capture(engine, camera)
                stop.hide()
                edge.update(label="stop_sign", instance_id=f"{episode_id}-stop", episode_id=episode_id,
                            frame_id=frame_id, changed_pixels_on_hide=changed_pixels(edge_rgb, capture(engine, camera)))
                assert edge["changed_pixels_on_hide"] > 10
                annotations.append(edge)
                save_frame(output / "stop_clipped.png", edge_rgb, edge)
            finally:
                stop.removeNode()

            # Positive control. The native model changes its Bullet collision mask with color.
            probe = spawn_actor(env, "car", 0, f"{episode_id}-paired")
            lane = ego.lane
            longitude, lateral = lane.local_coordinates(ego.position)
            position = lane.position(longitude + 13, lateral)
            light = engine.spawn_object(BaseTrafficLight, lane=lane, position=position, force_spawn=True,
                                        random_seed=SEED, name=f"{episode_id}-native-light")
            native = {}
            try:
                for color in COLORS:
                    getattr(light, "set_" + color)()
                    rgb = capture(engine, camera)
                    save_frame(output / f"native_{color}.png", rgb)
                    native[color] = (rgb, snapshot(env), light.body.getIntoCollideMask().getWord())
            finally:
                engine.clear_objects([light.id], force_destroy=True)

            # Render-only object, with no Bullet node, status, or controller feature.
            visual = {}
            for color in COLORS:
                face = light_face(engine.origin, color)
                camera_card_pose(face, ego, engine, 1.2, 11, 2.5)
                face_box = projected_box(face, camera, engine.render)
                rgb = capture(engine, camera)
                save_frame(output / f"vision_{color}.png", rgb, {**face_box, "label": f"vision_{color}"})
                visual[color] = (rgb, snapshot(env))
                face.removeNode()

            def compare(pairs):
                return {name: {"different_pixels": changed_pixels(pairs["red"][0], pairs[name][0]),
                               **{f"{key}_equal": pairs["red"][1][key] == pairs[name][1][key]
                                  for key in pairs["red"][1]}}
                        for name in ("green", "yellow")}

            results["native_light"] = compare(native)
            results["native_light_mask_by_color"] = {color: data[2] for color, data in native.items()}
            results["vision_only_light"] = compare(visual)
            results["paired_pose"] = {"ego": list(map(float, ego.position)), "heading_rad": float(ego.heading_theta),
                                      "camera_pos": list(camera.cam.getPos(engine.render)),
                                      "camera_hpr": list(camera.cam.getHpr(engine.render)), "seed": SEED}
            results["vision_only_pass"] = all(
                row["different_pixels"] > 10 and all(value for key, value in row.items() if key.endswith("_equal"))
                for row in results["vision_only_light"].values())
            results["paired_structured_actor_count"] = len(visual["red"][1]["structured_actor_context"])
            results["vision_only_pass"] &= results["paired_structured_actor_count"] > 0
            results["native_color_pixels_pass"] = all(row["different_pixels"] > 10
                                                      for row in results["native_light"].values())
            write_json(output / "paired_observations.json", {
                "native": {color: value[1] for color, value in native.items()},
                "vision": {color: value[1] for color, value in visual.items()},
            })
            engine.clear_objects([probe.id], force_destroy=True)

            count = 20
            started = time.perf_counter()
            for _ in range(count):
                capture(engine, camera)
            results["capture_fps"] = count / (time.perf_counter() - started)
            started = time.perf_counter()
            for _ in range(count):
                _, _, done, truncated, _ = env.step([0.0, 0.0])
                if done or truncated:
                    raise RuntimeError("Unexpected end during fixed-pose step benchmark")
            results["env_steps_per_s_with_image_observation"] = count / (time.perf_counter() - started)
            results["gpu_device_mib_render"] = gpu_used()
            results["custom_objects_removed"] = set(engine.get_objects()) == existing
            if sign_api_port is not None:
                results["combined_profile"] = profile_combined(engine, camera, sign_api_port)
                results["gpu_device_mib_combined"] = gpu_used()
    except Exception as exc:
        results["errors"]["runtime"] = repr(exc)
        raise
    finally:
        process = psutil.Process().memory_info()
        results["process_peak_rss_bytes"] = getattr(process, "peak_wset", process.rss)
        env.close()
        results["engine_closed"] = not engine_initialized()
        results["reset_counts_stable"] = len(results["episodes"]) == 3 and all(
            state["camera_sensor_window_counts"] == results["episodes"][0]["camera_sensor_window_counts"]
            and state["object_count"] == results["episodes"][0]["object_count"]
            and state["camera_parent_is_current_ego"] for state in results["episodes"])
        results["wall_seconds"] = time.perf_counter() - began
        write_json(output / "gt_annotations.json", annotations)
        results["files"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in sorted(output.iterdir()) if path.suffix in {".png", ".json"}
                            and path.name != "world.json"}
        write_json(output / "world.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/m0/world"))
    parser.add_argument("--resolution", choices=("640x360", "960x540"), default="640x360")
    parser.add_argument("--sign-api-port", type=int, help="Port of a local Uvicorn sign API")
    args = parser.parse_args()
    result = run(args.output, *map(int, args.resolution.split("x")), sign_api_port=args.sign_api_port)
    print(json.dumps(result, indent=2))
    if (not all(actor["status"] == "PASS" for actor in result["actors"].values())
            or not all(result[key] for key in ("vision_only_pass", "native_color_pixels_pass",
                                              "reset_counts_stable", "custom_objects_removed", "engine_closed"))):
        raise SystemExit(1)
