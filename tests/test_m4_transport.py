import threading
import time

import pytest

requests = pytest.importorskip("requests", reason="M4 dispatcher runs in the simulator environment")

from project2_ui.simulator.m4_evaluate import ratios, score
from project2_ui.simulator.m4_transport import ApiFailure, Exchange, Frame, Perception, dispatch_loop, sha


def frame(index):
    data = str(index).encode()
    return Frame(f"{'a' * 32}-{index}", "episode", "S01", index, time.monotonic(), index / 10, data, sha(data))


def wait_for(condition):
    for _ in range(200):
        if condition():
            return
        time.sleep(.01)
    pytest.fail("Dispatcher did not complete in time")


@pytest.mark.parametrize("failure", [None, ApiFailure("409 tracking_conflict"),
                                     ApiFailure("503 queue_full"), requests.Timeout("timeout")])
def test_latest_overwrite_reset_and_recovery(failure):
    exchange = Exchange(cache_items=1)
    sent = []
    unblock = threading.Event()

    class Client:
        def registry(self):
            return {"profile": "m2f", "instance_id": "inst"}

        def infer(self, image, model, metadata):
            sent.append((image, metadata))
            if image == b"0":
                assert unblock.wait(4)
                if failure:
                    raise failure
            return {"timing": {"stale_for_fusion": True}, "detections": []}

    worker = threading.Thread(target=dispatch_loop, args=(exchange, Client()))
    exchange.state = "running"
    worker.start()
    try:
        exchange.offer(frame(0), True)
        wait_for(lambda: len(sent) == 1)
        exchange.offer(frame(1), True)
        exchange.offer(frame(2), True)
        assert exchange.metrics["pending_overwritten"] == 1
        assert exchange.inflight.sequence == 0
        with exchange.condition:
            exchange.invalidate(clear_camera=True)
            exchange.state = "paused"
        unblock.set()
        wait_for(lambda: len(exchange.timeline) == 1)
        assert not exchange.cache
        assert exchange.metrics["abandoned"] == 1
        assert exchange.metrics["failed"] == int(failure is not None)
        with exchange.condition:
            exchange.state = "running"
        exchange.offer(frame(3), True)
        wait_for(lambda: exchange.metrics["accepted"] == 1)
        exchange.offer(frame(4), True)
        wait_for(lambda: exchange.metrics["accepted"] == 2)
        assert [bytes_ for bytes_, _ in sent] == [b"0", b"3", b"4"]
        assert [meta["frame_id"] for _, meta in sent] == [0, 0, 1]
        assert sent[0][1]["episode_id"] != sent[1][1]["episode_id"] == sent[2][1]["episode_id"]
        assert set(sent[2][1]) == {"episode_id", "frame_id", "reset", "strict_session",
                                   "source", "clock_domain", "source_timestamp_s"}
        assert exchange.metrics["inflight_max"] == 1
        assert exchange.metrics["stale"] == 2
        cached, receipt, _ = list(exchange.cache.values())[0]
        assert cached.jpeg == b"4"
        assert receipt["frame"]["sha256"] == sha(b"4")
        assert exchange.metrics["cache_evicted"] == 1
    finally:
        unblock.set()
        with exchange.condition:
            exchange.closed = True
            exchange.condition.notify_all()
        worker.join(5)
        assert not worker.is_alive()


@pytest.mark.parametrize("defect", ["instance", "version", "geometry", "stale_tracks", "clock", "episode"])
def test_response_contract_rejects_defects(monkeypatch, defect):
    client = Perception(8043)
    model = {"instance_id": "one", "model_versions": ["pinned"]}
    meta = {"episode_id": "episode", "source": "simulation", "frame_id": 0,
            "clock_domain": "host_monotonic", "source_timestamp_s": 20.}
    payload = {"status": "ok", "width": 640, "height": 360, "model_versions": model["model_versions"],
               "frame": dict(meta), "timing": dict(meta) | {"stale_for_fusion": True},
               "detections": [{"bbox_xyxy_px": [1, 1, 6, 6], "detector_score": .8, "track_id": None}]}
    instance = model["instance_id"]
    if defect == "instance":
        instance = "two"
    elif defect == "version":
        payload["model_versions"] = ["other"]
    elif defect == "geometry":
        payload["detections"][0]["bbox_xyxy_px"][2] = 648
    elif defect == "stale_tracks":
        payload["detections"][0]["track_id"] = "track"
    elif defect == "clock":
        payload["timing"]["clock_domain"] = "media"
    else:
        payload["frame"]["episode_id"] = "old"
    monkeypatch.setattr(client, "request", lambda *_args, **_kwargs: (payload, instance))
    with pytest.raises(ApiFailure):
        client.infer(b"jpeg", model, meta)


def test_matching_counts_duplicates_ignored_and_fine_outcomes():
    truth = [{"coarse_class": "traffic_light", "bbox_xyxy_px": [0, 0, 8, 8], "fine": "red",
              "visibility": "visible"},
             {"coarse_class": "traffic_light", "bbox_xyxy_px": [10, 0, 18, 8], "fine": "yellow",
              "visibility": "ignored"}]
    pred = {"coarse_class": "traffic_light", "detector_score": .9, "classifier_status": "known",
            "classifier_label": "green", "bbox_xyxy_px": [0, 0, 8, 8]}
    metrics, confusion, sizes = score(truth, [pred, pred | {"detector_score": .8},
                                            pred | {"bbox_xyxy_px": [10, 0, 18, 8]}])
    row = ratios(metrics)["traffic_light"]
    assert (row["tp"], row["fp"], row["fn"], row["suppressed"]) == (1, 1, 0, 1)
    assert row["f1"] == pytest.approx(2 / 3)
    assert row["fine_precision"] == 0
    assert confusion == {"traffic_light:red->green": 1}
    assert sizes == {"traffic_light:<16": 1}
