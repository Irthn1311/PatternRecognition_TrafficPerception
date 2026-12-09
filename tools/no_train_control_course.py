"""Isolated MetaDrive evaluation scenes. Actor truth is used only for evaluation."""

import math

from PIL import Image

from project2_ui.simulator.ground_range import panda_calibration
from project2_ui.simulator.journey_world import JourneyWorld
from project2_ui.simulator.m4_world import HEIGHT, WIDTH, action_for
from project2_ui.simulator.world_smoke import light_face


class ControlCourse(JourneyWorld):
    def __init__(self, spec):
        self.spec = spec
        super().__init__(spec["seed"])
        self.setup.update(scene=spec["id"], actors=spec["actors"])

    def _build_journey(self):
        for actor in self.spec["actors"]:
            self._spawn(actor["id"], actor["class"], self.origin_x + actor["forward"],
                        actor["side"], actor.get("heading", 0.))
        self.finish = self.origin_x + self.spec["end_m"]
        self.signal = None
        if self.spec.get("signal"):
            self.line_signal = self.origin_x + self.spec["signal"]
            self._pole("course-signal-post", self.line_signal + 4., 2.15, 2.25)
            self.signal = self._pose(self.root.attachNewNode("course-signal"), self.line_signal + 4., 2.15, 2.25)
            light_face(self.signal, "green")
        self.color = "green" if self.signal is not None else None

    def calibration(self):
        ego = self.env.agent
        lane = ego.lane
        longitudinal, _ = lane.local_coordinates(ego.position)
        return panda_calibration(self.camera.cam, self.env.engine.render, (WIDTH, HEIGHT), ego.position,
                                 lane.heading_theta_at(longitudinal), ego.LENGTH * .5)

    def control_pose(self):
        ego = self.env.agent
        front = float(ego.position[0]) + ego.LENGTH * .5
        return {"stop_offset_m": 1000., "speed_mps": float(ego.speed), "stop_pixel": None,
                "signal_offset_m": self.line_signal - front if self.signal is not None else 1000.,
                "signal_pixel": self._pixel(self.signal) if self.signal is not None else None}

    def step(self, longitudinal):
        ego = self.env.agent
        steer, _ = action_for(ego.lane, ego.position, ego.heading_theta, ego.speed)
        self.action = [steer, float(longitudinal)]
        for spec in self.spec["actors"]:
            speed = 0.
            for tick, value in spec["speed"]:
                if self.tick >= tick:
                    speed = value
            angle = spec.get("heading", 0.)
            self.actors[spec["id"]].set_velocity((math.cos(angle), math.sin(angle)), speed)
        _, _, done, truncated, info = self.env.step(self.action)
        self.tick += 1
        if any(info.get(key) for key in ("crash_vehicle", "crash_human", "crash_object", "crash_building")):
            self.outcome = "collision"
        elif ego.position[0] >= self.finish:
            self.outcome = "completed"
        elif done or truncated:
            self.outcome = "terminated"
        return self.outcome is None
