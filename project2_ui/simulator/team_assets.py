"""Install the hash-pinned official MetaDrive assets into the selected world environment."""

import argparse
import hashlib
import importlib.metadata
import json
import stat
import tempfile
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

PIN = "85e5dadc6c7436d324348f6e3d8f8e680c06b4db"
URL = "https://github.com/metadriverse/metadrive/releases/download/MetaDrive-0.4.3/assets.zip"
SHA256 = "4f0da9f5143a1258131c5b55f77bdf170c0f9bce8a9f18dd41b3678df779eac9"
SIZE = 134074203


def install(archive):
    package = importlib.metadata.distribution("metadrive-simulator")
    provenance = json.loads(package.read_text("direct_url.json") or "{}")
    if provenance.get("vcs_info", {}).get("commit_id") != PIN:
        raise ValueError("Install the pinned MetaDrive commit in the world environment")
    root = Path(package.locate_file("metadrive")).resolve()
    marker = root / "assets/.trafficperception-sha256"
    if marker.is_file() and marker.read_text().strip() == SHA256:
        return root
    if (root / "assets/version.txt").exists():
        raise FileExistsError("Assets already installed without this verification receipt. Use a fresh world environment.")
    if archive.stat().st_size != SIZE or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The official MetaDrive asset size or SHA-256 differs")
    with ZipFile(archive) as source:
        names = set()
        for row in source.infolist():
            path = PurePosixPath(row.filename)
            if (not path.parts or path.parts[0] != "assets" or ".." in path.parts or
                    "\\" in row.filename or ":" in row.filename or path.is_absolute() or
                    stat.S_ISLNK(row.external_attr >> 16) or row.filename.casefold() in names):
                raise ValueError("Unsafe or repeated MetaDrive member")
            names.add(row.filename.casefold())
        if source.testzip() or source.read("assets/version.txt").strip() != b"0.4.3":
            raise ValueError("MetaDrive archive CRC or version failed")
        with tempfile.TemporaryDirectory(dir=root) as staging:
            source.extractall(staging)
            assets = Path(staging) / "assets"
            (assets / marker.name).write_text(SHA256 + "\n")
            assets.rename(root / "assets")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        print(install(args.archive))
    else:
        with tempfile.TemporaryDirectory(prefix="traffic-metadrive-") as folder:
            archive = Path(folder) / "assets.zip"
            with urlopen(URL, timeout=45) as response, archive.open("xb") as destination:
                copyfileobj(response, destination)
            print(install(archive))
