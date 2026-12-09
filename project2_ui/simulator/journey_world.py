"""Two-junction MetaDrive course and bounded spectator for the course demonstration."""

import io
import math
import time

from metadrive.component.algorithm.BIG import BigGenerateMethod
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs.metadrive_env import MetaDriveEnv
from panda3d.core import Point2, Point3
from PIL import Image, ImageDraw

from .journey_control import JOURNEY
from .m4_world import DEV_SEED, HEIGHT, TICK, WIDTH, TrafficWorld, action_for
from .world_smoke import ACTORS, HPR, OFFSET, capture, light_face, make_card, stop_sign

VIEW_POSES = {"chase": ((0, -8.5, 4.1), (0, -20, 0)),
              "driver": ((-.28, .28, 1.46), (0, -4, 0)),
              "hood": ((0, 1.7, .96), (0, -3, 0))}
SPECTATOR_SIZE = (480, 270)
ROUTE_MAP_SEED = 31


class JourneyWorld(TrafficWorld):
    def __init__(self, seed=DEV_SEED, timing=0):
        self.setup = {"scene": JOURNEY, "seed": seed, "timing": timing, "map_seed": ROUTE_MAP_SEED}
        self.tick, self.action = 0, [0., 0.]
        self.objects, self.faces, self.actors = [], {}, {}
        self.view = "chase"
        self.decision = None
        self.outcome = None
        self.env = MetaDriveEnv({
            "map_config": {"type": BigGenerateMethod.BLOCK_SEQUENCE, "config": "XX", "lane_num": 2,
                           "lane_width": 3.5, "exit_length": 44},
            "start_seed": ROUTE_MAP_SEED, "num_scenarios": 1, "traffic_density": 0, "random_spawn_lane_index": False,
            "use_render": False, "image_observation": True, "norm_pixel": False,
            "show_interface": False, "show_logo": False, "show_fps": False,
            "window_size": (WIDTH, HEIGHT), "horizon": 950, "decision_repeat": 5,
            "physics_world_step_size": .02, "crash_vehicle_done": True, "crash_human_done": True,
            "vehicle_config": {"image_source": "rgb_camera", "show_navi_mark": False,
                               "spawn_lane_index": (">", ">>", 1), "destination": "2X1_1_"},
            "sensors": {"rgb_camera": (RGBCamera, WIDTH, HEIGHT),
                        "spectator": (RGBCamera, *SPECTATOR_SIZE)},
        })
        try:
            self.env.reset(seed=ROUTE_MAP_SEED)
            engine, ego = self.env.engine, self.env.agent
            self.camera = engine.get_sensor("rgb_camera")
            self.camera.track(ego.origin, OFFSET, HPR)
            self.spectator = engine.get_sensor("spectator")
            self.spectator.buffer.setActive(False)
            self.root = engine.origin.attachNewNode("journey-static")
            self.lane = ego.lane
            self.start, self.lateral = self.lane.local_coordinates(ego.position)
            self._route()
            self._build_journey()
            self.set_view("chase")
        except BaseException:
            self.env.close()
            raise

    def _route(self):
        graph = self.env.current_map.road_network.graph
        lane = self.lane
        self.lanes = [lane]
        while lane.index[1] in graph:
            node = lane.index[1]
            straight = [(target, lanes) for target, lanes in graph[node].items()
                        if abs(lanes[-1].heading_theta_at(lanes[-1].length) - lane.heading_theta_at(0)) < .01]
            if not straight:
                break
            if len(straight) != 1 or len(straight[0][1]) != 2:
                raise RuntimeError("The route must remain a continuous two-lane carriageway")
            endpoint = lane.position(lane.length, 0)
            lane = min(straight[0][1], key=lambda candidate: math.dist(endpoint, candidate.position(0, 0)))
            self.lanes.append(lane)
        first, second = [lane for lane in self.lanes if "X1_0" in lane.index[1]]
        self.line_stop = float(first.position(0, 0)[0]) - 2.3
        self.line_signal = float(second.position(0, 0)[0]) - 2.3
        self.finish = float(self.lanes[-1].position(self.lanes[-1].length, 0)[0]) - 5.0
        after = float(second.position(second.length, 0)[0])
        self.crosswalk = after + 6
        self.track_y = float(self.lane.position(0, 0)[1])
        self.stop_x = self.line_stop + 1.2
        self.light_x = self.line_signal + 5.2
        self.origin_x = float(self.env.agent.position[0])
        if any(float(l.position(l.length, 0)[0]) <= float(l.position(0, 0)[0]) for l in self.lanes):
            raise RuntimeError("The longitudinal coordinate requires the eastbound corridor")
        self.setup.update(route=[list(l.index) for l in self.lanes], lanes_per_direction=2,
                          junctions=2, stop_line_x=self.line_stop, signal_line_x=self.line_signal,
                          crosswalk_x=self.crosswalk, goal_x=self.finish, start_x=self.origin_x,
                          initial_pose=list(map(float, self.env.agent.position)))

    def _location(self, ahead, side):
        # Rendering uses MetaDrive's lane basis, including the signed lateral axis.
        x = ahead
        a = float(self.lane.position(0, side)[1])
        return (x, a), 0.

    def _build_journey(self):
        self._pole("journey-stop-post", self.stop_x, 2.8, 1.65)
        self.stop_face = self._pose(stop_sign(self.root), self.stop_x, 2.8, 1.65)
        self._pole("journey-signal-post", self.light_x, 2.15, 2.25)
        self.signal = self._pose(self.root.attachNewNode("journey-signal"), self.light_x, 2.15, 2.25)
        self.faces = {color: light_face(self.signal, color) for color in ("red", "yellow", "green")}
        for i, x in enumerate((self.line_stop, self.line_signal)):
            line = make_card(self.root, f"stop-line-{i}", Image.new("RGB", (8, 8), "#eeeeea"), 6.7, .34)
            self._pose(line, x, -1.75, .035).setP(90)
        for i in range(12):
            stripe = make_card(self.root, f"crosswalk-{i}", Image.new("RGB", (8, 8), "#eeeeea"), .65, 2.7)
            self._pose(stripe, self.crosswalk, 1.15 - i * 1.12, .035).setP(90)
        self.lead_start_x = self.crosswalk + 10
        self._spawn("lead", "car", self.lead_start_x, 0., 0.)
        # Leave the lead on the through lane until its scripted departure.
        last = self.lanes[-1]
        lanes = self.env.current_map.road_network.graph[last.index[0]][last.index[1]]
        adjacent = next(lane for lane in lanes if lane.index != last.index)
        self.lead_park_x = self.finish + 1.5
        self.lead_park_y = float(adjacent.position(adjacent.length, 0)[1])
        self.setup["lead_route"] = {"departure_tick": 190, "lane_change_start_x": self.lead_start_x,
                                    "lane_change_end_x": self.finish, "park_xy": [self.lead_park_x, self.lead_park_y]}
        self._spawn("oncoming", "truck", self.finish - 11, -10.5, math.pi)
        self._spawn("crossing", "pedestrian", self.crosswalk, 3.2, math.pi / 2)
        for start, end in ((14, self.line_stop - 5), (self.line_stop + 39, self.line_signal - 5),
                           (self.crosswalk + 3, self.finish - 2)):
            if end <= start:
                continue
            shoulder = make_card(self.root, "sidewalk", Image.new("RGB", (4, 4), "#9a9689"), 1.65, end - start)
            self._pose(shoulder, (start + end) / 2, 4.2, .034).setP(90)
            self._roadside((start + end) / 2, 10.)
        self._phase()

    def _roadside(self, x, side):
        texture = Image.new("RGBA", (64, 88))
        drawer = ImageDraw.Draw(texture)
        drawer.rectangle((28, 47, 35, 87), fill="#5c4b3d")
        for box, color in (((5, 29, 57, 70), "#3f674b"), ((12, 7, 53, 53), "#608254"),
                           ((8, 22, 40, 55), "#78945b"), ((28, 24, 60, 61), "#49754f")):
            drawer.ellipse(box, fill=color)
        for i in range(3):
            tree = self._pose(make_card(self.root, "roadside-tree", texture, 2.8, 4.), x + i * 5, side - i, 2.)
            self._pose(make_card(self.root, "roadside-tree-side", texture, 2.8, 4.),
                       x + i * 5, side - i, 2.).setH(tree.getH() + 90)

    def _spawn(self, name, kind, x, side, heading):
        cls = ACTORS[kind][0]
        position, _ = self._location(x, side)
        kwargs = {"name": "journey-" + name, "random_seed": self.setup["seed"]}
        if kind == "pedestrian":
            kwargs.update(position=position, heading_theta=heading)
        else:
            kwargs["vehicle_config"] = {**self.env.config["vehicle_config"],
                                        "spawn_position_heading": (position, heading),
                                        "navigation_module": None, "show_navi_mark": False}
        self.actors[name] = self.env.engine.spawn_object(cls, force_spawn=True, **kwargs)

    def _phase(self):
        phase = (self.tick + self.setup["timing"]) % 130
        self.color = "red" if phase < 55 else "green" if phase < 112 else "yellow"
        for state, face in self.faces.items():
            face.show() if state == self.color else face.hide()

    def set_view(self, view):
        self.view = view
        if view in VIEW_POSES:
            self.spectator.track(self.env.agent.origin, *VIEW_POSES[view])

    def spectator_jpeg(self):
        if self.view == "overhead":
            image = self._overhead()
        else:
            self.spectator.buffer.setActive(True)
            try:
                image = Image.fromarray(capture(self.env.engine, self.spectator))
            finally:
                self.spectator.buffer.setActive(False)
        with io.BytesIO() as output:
            image.save(output, format="JPEG", quality=80)
            return output.getvalue()

    def _overhead(self):
        width, height = SPECTATOR_SIZE
        image = Image.new("RGB", SPECTATOR_SIZE, "#122628")
        draw = ImageDraw.Draw(image)
        scale = (width - 34) / (self.finish - self.origin_x + 16)

        def point(x, y):
            return 17 + (x - self.origin_x + 4) * scale, height / 2 - (y - self.track_y - 5) * 6

        for a, values in self.env.current_map.road_network.graph.items():
            for b, lanes in values.items():
                for lane in lanes:
                    points = [tuple(map(float, lane.position(lane.length * i / 8, 0))) for i in range(9)]
                    draw.line([point(*pos) for pos in points], fill="#304442", width=5, joint="curve")
        draw.line([point(self.origin_x, self.track_y), point(self.finish, self.track_y)], fill="#7e9c83", width=2)
        for name, x in (("STOP", self.line_stop), ("SIGNAL", self.line_signal), ("CROSSWALK", self.crosswalk)):
            px, py = point(x, self.track_y)
            draw.line((px, py - 15, px, py + 15), fill="#e9b976", width=2)
            draw.text((px, py + 32), name, anchor="mt", fill="#f5e6cb")
        for actor, color in [(self.env.agent, "#8fffe0"), *((v, "#e5cfb1") for v in self.actors.values())]:
            px, py = point(*map(float, actor.position))
            draw.rounded_rectangle((px - 6, py - 4, px + 6, py + 4), 2, fill=color)
        draw.text((17, 18), "SCHEMATIC VIEW  /  ROAD GRAPH AND WORLD STATE", fill="#b9dfc9")
        return image

    def _pixel(self, node):
        camera = self.camera.cam
        position = camera.getRelativePoint(node, Point3(0, 0, 0))
        xy = Point2()
        if not camera.node().getLens().project(position, xy) or not (-1 <= xy.x <= 1 and -1 <= xy.y <= 1):
            return None
        return (float((xy.x + 1) * WIDTH / 2), float((1 - xy.y) * HEIGHT / 2))

    def control_pose(self):
        ego = self.env.agent
        front = float(ego.position[0]) + ego.LENGTH * .5
        return {"stop_offset_m": self.line_stop - front, "signal_offset_m": self.line_signal - front,
                "stop_pixel": self._pixel(self.stop_face), "signal_pixel": self._pixel(self.signal),
                "speed_mps": float(ego.speed)}

    def _move_lead(self):
        lead = self.actors["lead"]
        x, y = lead.position
        if self.tick < 190 or x >= self.lead_park_x - .02:
            lead.set_velocity((0., 0.))
            return
        next_x = min(x + 3.5 * TICK, self.lead_park_x)
        u = max(0., min(1., (next_x - self.lead_start_x) / (self.finish - self.lead_start_x)))
        # Follow a fixed smooth lane change with velocity at each physics step.
        target_y = self.track_y + (self.lead_park_y - self.track_y) * u * u * (3. - 2. * u)
        vx, vy = (next_x - x) / TICK, (target_y - y) / TICK
        lead.set_heading_theta(math.atan2(vy, vx))
        lead.set_velocity((vx, vy))

    def step(self, longitudinal=None):
        ego = self.env.agent
        steer, pace = action_for(ego.lane, ego.position, ego.heading_theta, ego.speed)
        self.action = [steer, pace if longitudinal is None else float(longitudinal)]
        people_speed = 1.15 if 295 + self.setup["timing"] <= self.tick < 371 + self.setup["timing"] else 0.
        self.actors["crossing"].set_velocity((0, 1), people_speed)
        self._move_lead()
        oncoming = self.actors["oncoming"]
        oncoming.set_velocity((-1, 0), 3.8 if oncoming.position[0] > 8 else 0.)
        _, _, done, truncated, info = self.env.step(self.action)
        self.tick += 1
        self._phase()
        if info.get("crash_vehicle") or info.get("crash_human") or info.get("crash_object"):
            self.outcome = "collision"
        elif ego.position[0] >= self.finish:
            self.outcome = "completed"
        elif done or truncated:
            self.outcome = "terminated"
        return self.outcome is None

    def telemetry(self):
        data = super().telemetry()
        x = data["ego_position"][0]
        data.update(progress=max(0., min(1., (x - self.origin_x) / (self.finish - self.origin_x))),
                    route_m=self.finish - self.origin_x, travelled_m=max(0., x - self.origin_x),
                    decision=self.decision, outcome=self.outcome,
                    stop_offset_m=self.line_stop - x - self.env.agent.LENGTH * .5,
                    signal_offset_m=self.line_signal - x - self.env.agent.LENGTH * .5)
        return data
