"""Collect actual standalone or reuse-launcher endpoint and lifecycle evidence."""

import argparse
import json
from pathlib import Path

import psutil
import requests

from tools.probe_team_restart import until


def run(api, bridge, ui):
    http = requests.Session()
    http.trust_env = False
    bridge_url = f"http://127.0.0.1:{bridge}/sim-live/"
    api_url = f"http://127.0.0.1:{api}/models"
    ui_url = f"http://127.0.0.1:{ui}/"

    def get(path):
        response = http.get(path, timeout=2)
        response.raise_for_status()
        return response

    def status():
        return get(bridge_url + "status").json()

    def command(action, **kwargs):
        response = http.post(bridge_url + "command", json={"action": action, **kwargs}, timeout=2)
        response.raise_for_status()

    until(lambda: status()["api"]["status"] == "ready")
    registry = get(api_url).json()
    assert registry["full_frame"]["device"] == "cuda" and get(ui_url).ok
    assert get(ui_url + "sim-live/status").json()["api"]["instance_id"] == registry["instance_id"]
    listeners = {link.laddr.port: {"address": link.laddr.ip, "pid": link.pid}
                 for link in psutil.net_connections("tcp") if link.status == psutil.CONN_LISTEN and
                 link.laddr.port in {api, bridge, ui}}
    assert len(listeners) == 3 and all(row["address"] == "127.0.0.1" for row in listeners.values())
    assert len({row["pid"] for row in listeners.values()}) == 3
    evidence = []
    for scene in ("S01", "S02", "S03"):
        command("start", scene=scene)
        try:
            def accepted():
                state = status()
                if state["state"] == "error":
                    raise RuntimeError(state["error"])
                latest = state["latest"]
                return latest if latest and latest["world_episode"] == state["episode"] else None
            latest = until(accepted)
            assert latest["scene"] == scene and latest["instance_id"] == registry["instance_id"]
            evidence.append(latest)
        finally:
            if status()["state"] in {"running", "paused", "ended", "error"}:
                command("stop")
                until(lambda: status()["state"] == "idle")
    return {"status": "PASS", "device": "cuda", "instance": registry["instance_id"],
            "listeners": listeners, "scenes": evidence, "stopped_last_scene": status()["state"] == "idle"}


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("api", type=int)
    args.add_argument("bridge", type=int)
    args.add_argument("ui", type=int)
    args.add_argument("output", type=Path)
    params = args.parse_args()
    params.output.parent.mkdir(parents=True, exist_ok=True)
    with params.output.open("x", encoding="utf-8") as handle:
        json.dump(run(params.api, params.bridge, params.ui), handle, indent=2)
