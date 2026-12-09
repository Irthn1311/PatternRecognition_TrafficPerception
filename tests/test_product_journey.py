from project2_ui.simulator.journey_control import Supervisor, associated_label


def row(kind, label, bbox=(10, 10, 20, 20), status="known"):
    return {"coarse_class": kind, "classifier_label": label,
            "classifier_status": status, "bbox_xyxy_px": bbox, "detector_score": .7}


def pose(stop=3., signal=20., speed=0.):
    return {"stop_offset_m": stop, "signal_offset_m": signal, "speed_mps": speed,
            "stop_pixel": (15, 15), "signal_pixel": (15, 15)}


def test_rejection_or_other_light_cannot_release_hold():
    control = Supervisor(stop_released=True)
    observations = [row("traffic_light", "green", (100, 100, 110, 110)),
                    row("traffic_light", "green", status="unknown")]
    assert control.decide(pose(signal=3.), observations, .5)[:2] == (-1., "signal_unknown_hold")
    assert not control.signal_cleared
    assert associated_label(observations, "traffic_light", None) is None


def test_stop_requires_association_and_four_stopped_decisions():
    control = Supervisor()
    assert control.decide(pose(speed=.8), [], .5)[:2] == (-1., "stop_unknown_hold")
    observation = [row("traffic_sign", "Stop")]
    assert control.decide(pose(speed=1.), observation, .5)[:2] == (-1., "stop_observed_brake")
    for _ in range(3):
        assert control.decide(pose(), [], .5)[0] == -1.
    assert control.decide(pose(), [], .5)[:2] == (.5, "stop_observed_release")


def test_green_requires_known_light_near_line():
    control = Supervisor(stop_released=True)
    for state in ("red", "yellow"):
        assert control.decide(pose(signal=3.), [row("traffic_light", state)], .4)[:2] == (
            -1., f"signal_observed_{state}")
    assert control.decide(pose(signal=3.), [row("traffic_light", "green")], .4)[:2] == (
        .4, "signal_observed_green")
