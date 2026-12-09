"""Ground intersections from RGB boxes and a calibrated perspective camera."""

from dataclasses import dataclass
import math

VEHICLES = frozenset(("car", "truck", "bus", "motorcycle", "bicycle"))
HAZARD_CLASSES = VEHICLES | {"person"}


@dataclass(frozen=True)
class Calibration:
    size: tuple[int, int]
    center_xyz: tuple[float, float, float]
    ray: tuple[float, float, float]
    per_pixel_x: tuple[float, float, float]
    per_pixel_y: tuple[float, float, float]
    ego_xy: tuple[float, float]
    heading: float
    front_m: float
    ground_z: float = 0.

    def ground(self, u, v):
        du, dv = u - self.size[0] / 2, v - self.size[1] / 2
        ray = tuple(a + du * x + dv * y for a, x, y in zip(self.ray, self.per_pixel_x, self.per_pixel_y))
        z = self.center_xyz[2] - self.ground_z
        if not math.isfinite(z) or not .2 <= z <= 3. or not all(map(math.isfinite, ray)):
            return None
        if ray[2] >= -.025 * math.hypot(ray[0], ray[1]):
            return None
        scale = -z / ray[2]
        x, y = (c + scale * d - e for c, d, e in zip(self.center_xyz, ray, self.ego_xy))
        cos, sin = math.cos(self.heading), math.sin(self.heading)
        return x * cos + y * sin, -x * sin + y * cos


@dataclass(frozen=True)
class GroundEstimate:
    category: str
    track: int | None
    status: str
    gap_m: float | None = None
    uncertainty_m: float | None = None
    lateral_m: tuple[float, float] | None = None


def estimate(calibration, detection):
    category, track = detection["coarse_class"], detection.get("track_id")
    x1, y1, x2, y2 = detection["bbox_xyxy_px"]
    w, h = calibration.size
    if x1 < 2 or x2 > w - 2 or y1 < 2 or not 2 <= y2 <= h - 3 or x2 - x1 < 5 or y2 - y1 < 9:
        return GroundEstimate(category, track, "truncated_or_small")
    u = (x1 + x2) / 2
    contacts = [calibration.ground(x, y) for x, y in
                ((u, y2), (u, y2 - 2), (u, y2 + 2), (x1, y2), (x2, y2))]
    if any(contact is None for contact in contacts):
        return GroundEstimate(category, track, "invalid_ray")
    center, high, low, left, right = contacts
    gap = center[0] - calibration.front_m
    spread = max(abs(high[0] - center[0]), abs(low[0] - center[0])) + .35
    if not 0 <= gap <= 22 or spread > 2:
        return GroundEstimate(category, track, "out_of_range")
    return GroundEstimate(category, track, "valid", gap, spread,
                          tuple(sorted((left[1] - .12, right[1] + .12))))


def panda_calibration(camera, origin, size, ego_xy, heading, front_m):
    """Read the fixed RGB camera lens and pose, with no access to actor objects."""
    from panda3d.core import Point2, Point3

    position = origin.getRelativePoint(camera, Point3(0., 0., 0.))

    def direction(u, v):
        near, far = Point3(), Point3()
        if not camera.node().getLens().extrude(Point2(u, v), near, far):
            raise ValueError("Cannot unproject the RGB camera")
        return origin.getRelativePoint(camera, far) - position

    ray = direction(0., 0.)
    dx = direction(1., 0.) - ray
    dy = direction(0., -1.) - ray
    return Calibration(size, tuple(position), tuple(ray), tuple(dx * (2. / size[0])),
                       tuple(dy * (2. / size[1])), tuple(ego_xy), heading, front_m)
