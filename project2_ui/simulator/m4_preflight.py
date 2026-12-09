"""Verify the installed frozen model, preserve historical evidence and record Windows runtime."""

import importlib.metadata
import json
import platform
import shutil
import subprocess
from pathlib import Path

import psutil

from project1_api.restore_m2f import locked_sources

from .m4_evaluate import write
from .m4_transport import Perception, sha

BASE = "de999c010fedfb5cd253f0d94511708b8875ede5"
PROTECTED = ["results/m0", "results/m1", "results/m2", "results/m2r", "results/m2h", "results/m2f",
             "results/m3", "results/m3r", "results/m3i", "project3_ml/notebooks"]
ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    return subprocess.check_output([str(arg) for arg in args], cwd=ROOT, text=True, encoding="utf-8").strip()


def integrity():
    freeze, code, _ = locked_sources()
    checks = {}
    for model in freeze["models"].values():
        path = ROOT / model["path"]
        digest = sha(path.read_bytes())
        if digest != model["sha256"]:
            raise ValueError(f"Frozen checkpoint differs: {model['path']}")
        checks[model["path"]] = {"sha256": digest, "bytes": path.stat().st_size}
    historic = json.loads((ROOT / "results/m3i/summary.json").read_bytes())["sha256_index"]
    for filename, item in historic.items():
        data = (ROOT / filename).read_bytes()
        if len(data) != item["bytes"] or sha(data) != item["sha256"]:
            raise ValueError(f"Historical receipt differs: {filename}")
    if command("git", "diff", "--name-only", BASE, "--", *PROTECTED, *code):
        raise ValueError("Protected Git files differ from M3-I base")
    return {"status": "PASS", "base": BASE, "frozen_code_and_config": code,
            "checkpoints": checks, "m3i_index_count": len(historic), "m3i_verified": sorted(historic),
            "remote_refs": dict(line.split("\t")[::-1] for line in command("git", "ls-remote", "--heads", "origin").splitlines())}


def environment(port):
    envs = {}
    interpreters = {"world": ".venv-world/Scripts/python.exe", "ml": ".venv-ml/Scripts/python.exe"}
    for name, path in interpreters.items():
        checked = subprocess.run(["uv", "pip", "check", "--python", str(ROOT / path)],
                                 cwd=ROOT, check=True, capture_output=True, text=True)
        envs[name] = {"interpreter": path, "python": command(ROOT / path, "--version"),
                      "pip_check": (checked.stdout + checked.stderr).strip()}
    script = ("import json,torch,torchvision;print(json.dumps(dict(torch=torch.__version__, "
              "torchvision=torchvision.__version__, cuda=torch.version.cuda, available=torch.cuda.is_available())))")
    envs["ml"]["runtime"] = json.loads(command(ROOT / interpreters["ml"], "-c", script))
    dist = importlib.metadata.distribution("metadrive-simulator")
    envs["world"]["metadrive"] = {"version": dist.version, **json.loads(dist.read_text("direct_url.json"))}
    envs["world"]["panda3d"] = importlib.metadata.version("panda3d")
    asset = ROOT / ".venv-world/Lib/site-packages/metadrive/assets/version.txt"
    envs["world"]["asset_version"] = asset.read_text().strip()
    model = Perception(port).registry()
    cpu = command("powershell.exe", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name")
    return {"status": "PASS", "platform": platform.platform(), "cpu": cpu,
            "logical_cpu": psutil.cpu_count(), "physical_cpu": psutil.cpu_count(logical=False),
            "ram_bytes": psutil.virtual_memory().total, "free_disk_bytes": shutil.disk_usage(ROOT).free,
            "node": command("node", "--version"), "envs": envs, "registry": model, "api_port": port,
            "gpu": command("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                           "--format=csv,noheader")}


if __name__ == "__main__":
    destination = ROOT / "results/m4"
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "integrity.json", integrity())
    write(destination / "environment.json", environment(8043))
