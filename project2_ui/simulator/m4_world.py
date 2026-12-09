"""MetaDrive ownership, fixed traffic geometry and an independent Level A controller."""

import io
import math
import time
from dataclasses import dataclass

from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs.metadrive_env import MetaDriveEnv
from PIL import Image

from .world_smoke import ACTORS, HPR, OFFSET, capture, light_face, make_card, stop_sign

WIDTH, HEIGHT = 640, 360
TICK = .1
SCENES = {"S01": "Straight approach · STOP", "S02": "Intersection · traffic signal", "S03": "Mixed traffic"}
DEV_SEED = 31
GALLERY_SEED = 53
EVAL_SEEDS = (72, 83, 94)
EVAL_TICKS = (0, 4, 8, 12, 16, 20, 24, 28, 32, 36)
ACTOR_PLACEMENT = {"car": (16, -0.2, 4), "truck": (25, -2.9, 3),
                   "pedestrian": (15, 3.1, 1.1), "cyclist": (22, 2.3, 2.8)}


def scenario(scene, seed):
    if scene not in SCENES or seed not in (DEV_SEED, GALLERY_SEED, *EVAL_SEEDS):
        raise ValueError("Unknown scenario or seed")
    return {
        "scene": scene, "seed": seed,
        "split": ("development" if seed == DEV_SEED else "gallery_development" if seed == GALLERY_SEED else "evaluation"),
        "map": "X" if scene == "S02" else "S", "tick_s": TICK,
        "camera": {"width": WIDTH, "height": HEIGHT, "offset": OFFSET, "hpr": HPR},
        "spawn_policy": "MetaDrive default ego lane", "horizon_steps": 1200,
        "layout_offset_m": {DEV_SEED: 0., GALLERY_SEED: .18, 72: -.35, 83: .6, 94: -.7}[seed],
        "controlled_target_mps": 4., "signal_phases_tick": [0, 12, 24, 40],
        "stop": {"offset_m": 17, "lateral_m": 2.5, "height_m": 1.65},
        "signal": {"offset_m": 22, "lateral_m": 1.6, "height_m": 2.65},
        "stop_line_offset_m": 19,
        "actors": ACTOR_PLACEMENT if scene == "S03" else {},
    }


def action_for(lane, position, heading, speed):
    longitudinal, lateral = lane.local_coordinates(position)
    target = lane.heading_theta_at(longitudinal + 3)
    yaw_error = (target - heading + math.pi) % (2 * math.pi) - math.pi
    steer = max(-.5, min(.5, 1.3 * yaw_error - .12 * lateral))
    throttle = max(-.25, min(.58, .22 * (4. - speed)))
    return [float(steer), float(throttle)]


@dataclass
class RenderObject:
    coarse: str
    instance: str
    node: object
    fine: object = None


class TrafficWorld:
    def __init__(self, scene, seed=DEV_SEED):
        self.setup = scenario(scene, seed)
        self.tick = 0
        self.objects = []
        self.faces = {}
        self.actors = {}
        self.action = [0., 0.]
        self.env = MetaDriveEnv({
            "map": self.setup["map"], "start_seed": seed, "num_scenarios": 1, "traffic_density": 0,
            "use_render": False, "image_observation": True, "norm_pixel": False,
            "show_interface": False, "show_logo": False, "show_fps": False, "window_size": (WIDTH, HEIGHT),
            "sensors": {"rgb_camera": (RGBCamera, WIDTH, HEIGHT)}, "horizon": self.setup["horizon_steps"],
            "decision_repeat": 5, "physics_world_step_size": .02,
            "vehicle_config": {"image_source": "rgb_camera", "show_navi_mark": False,
                               "lidar": {"num_lasers": 120, "distance": 50, "num_others": 2}},
        })
        try:
            self.env.reset(seed=seed)
            self.camera = self.env.engine.get_sensor("rgb_camera")
            self.camera.track(self.env.agent.origin, OFFSET, HPR)
            self.lane = self.env.agent.lane
            self.start, self.lateral = self.lane.local_coordinates(self.env.agent.position)
            self.setup["spawn_lane"] = list(self.lane.index)
            self.setup["spawn_position"] = list(map(float, self.env.agent.position))
            self.setup["spawn_heading_rad"] = float(self.env.agent.heading_theta)
            self.root = self.env.engine.origin.attachNewNode("m4-world-fixtures")
            self._build()
        except BaseException:
            self.env.close()
            raise

    def _location(self, ahead, side):
        s = self.start + ahead
        lateral = self.lateral + side + self.setup["layout_offset_m"]
        return self.lane.position(s, lateral), self.lane.heading_theta_at(s)

    def _pose(self, node, ahead, side, height):
        (x, y), heading = self._location(ahead, side)
        node.setPos(float(x), float(y), height)
        node.setH(math.degrees(heading) - 90)
        return node

    def _build(self):
        scene = self.setup["scene"]
        if scene in {"S01", "S03"}:
            self._pole("sign_post", 17, 2.5, 1.65)
            stop = self._pose(stop_sign(self.root), 17, 2.5, 1.65)
            self.objects.append(RenderObject("sign", "stop", stop, 14))
        if scene == "S02":
            self._pole("signal_post", 22, 1.6, 2.65)
            signal = self._pose(self.root.attachNewNode("m4-fixed-signal"), 21.97, 1.6, 2.65)
            self.faces = {color: light_face(signal, color) for color in ("red", "yellow", "green")}
            self.objects.append(RenderObject("traffic_light", "signal", signal))
            self.set_color("red")
            line = make_card(self.root, "stop_line", Image.new("RGB", (8, 8), "#ece9e4"), 3.0, .35)
            self._pose(line, 19, -self.setup["layout_offset_m"], .025).setP(90)
        for label, (distance, side, speed) in self.setup["actors"].items():
            actor_class = ACTORS[label][0]
            position, heading = self._location(distance, side)
            kwargs = {"random_seed": self.setup["seed"], "name": f"m4-{label}"}
            if label in {"car", "truck"}:
                kwargs["vehicle_config"] = {
                    **self.env.config["vehicle_config"], "spawn_position_heading": (position, heading),
                    "navigation_module": None, "show_navi_mark": False,
                }
            else:
                kwargs.update(position=position, heading_theta=heading)
            actor = self.env.engine.spawn_object(actor_class, force_spawn=True, **kwargs)
            actor.set_velocity((math.cos(heading), math.sin(heading)), speed)
            self.actors[label] = (actor, heading, speed)
            self.objects.append(RenderObject(label, label, actor.origin))

    def _pole(self, name, ahead, side, height):
        pole = make_card(self.root, name, Image.new("RGB", (8, 8), "#60656b"), .09, height)
        self._pose(pole, ahead + .04, side, height / 2)

    def set_color(self, color):
        for name, face in self.faces.items():
            face.show() if name == color else face.hide()
        if self.faces:
            self.color = color
            self.objects[0].fine = color

    def step(self):
        ego = self.env.agent
        self.action = action_for(ego.lane, ego.position, ego.heading_theta, ego.speed)
        for actor, heading, speed in self.actors.values():
            actor.set_velocity((math.cos(heading), math.sin(heading)), speed)
        _, _, done, truncated, _ = self.env.step(self.action)
        self.tick += 1
        if self.faces:
            phase = self.tick % 40
            self.set_color("red" if phase < 12 else "yellow" if phase < 24 else "green")
        return not (done or truncated)

    def rgb(self):
        frame = capture(self.env.engine, self.camera)
        return frame, time.monotonic()

    def jpeg(self):
        rgb, stamp = self.rgb()
        with io.BytesIO() as output:
            Image.fromarray(rgb).save(output, format="JPEG", quality=88)
            return output.getvalue(), stamp

    def telemetry(self):
        ego = self.env.agent
        return {"tick": self.tick, "sim_time_s": round(self.tick * TICK, 3),
                "speed_mps": float(ego.speed), "applied_action": self.action,
                "controller": "Level A · route geometry and ego state",
                "ego_position": list(map(float, ego.position))}

    def graphics(self):
        gsg = self.camera.buffer.getGsg()
        return {"vendor": gsg.getDriverVendor(), "renderer": gsg.getDriverRenderer(),
                "version": gsg.getDriverVersion(),
                "cameras": self.env.engine.render.findAllMatches("**/+Camera").getNumPaths(),
                "windows": self.env.engine.graphicsEngine.getNumWindows()}

    def close(self):
        self.env.close()
