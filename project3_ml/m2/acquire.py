"""Fetch the official dataset archives with bounded resumable HTTP ranges."""
import argparse
import io
import re
import shutil
import struct
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

ROOT = Path("datasets/downloads/m2")
ERDA = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c"
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
SOURCES = {
    "gtsdb": (ERDA + "/FullIJCNN2013.zip", "FullIJCNN2013.zip", 1661866983),
    "gtsdb_train": (ERDA + "/TrainIJCNN2013.zip", "TrainIJCNN2013.zip", 1104177081),
    "gtsdb_test": (ERDA + "/TestIJCNN2013.zip", "TestIJCNN2013.zip", 555674823),
    "coco_labels": (COCO + "/annotations/annotations_trainval2017.zip", "coco_annotations.zip", 252907541),
    "coco_images": (COCO + "/zips/val2017.zip", "val2017.zip", 815585330),
}


class ArchiveIndex(io.RawIOBase):
    """Small exact reads for ZIP directory discovery over HTTPS."""
    def __init__(self, url, size, cache):
        self.url, self.size, self.cache, self.position = url, size, cache, 0
        self.cache.mkdir(parents=True, exist_ok=True)

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = {0: 0, 1: self.position, 2: self.size}[whence] + offset
        if self.position < 0:
            raise OSError("Negative ZIP offset")
        return self.position

    def read(self, size=-1):
        stop = self.size if size < 0 else min(self.size, self.position + size)
        if stop <= self.position:
            return b""
        first, last = self.position, stop - 1
        self.position = stop
        return self.read_range(first, last)

    def read_range(self, first, last):
        p = ranged(self.url, first, last, self.size, self.cache / f"{first}-{last}.bin")
        return p.read_bytes()


class RemoteArchive:
    """CRC-verified selective member extraction from an official ZIP."""
    def __init__(self, source):
        url, _, size = SOURCES[source]
        self.reader = ArchiveIndex(url, size, ROOT / f"{source}_members")
        with ZipFile(self.reader) as archive:
            self.members = {item.filename: item for item in archive.infolist()}

    def namelist(self):
        return list(self.members)

    def read(self, name):
        member = self.members[name]
        first = member.header_offset
        # One request fetches the local header, filename/extra and compressed body.
        last = min(self.reader.size - 1, first + member.compress_size + 512)
        raw = self.reader.read_range(first, last)
        if raw[:4] != b"PK\x03\x04":
            raise ValueError("Invalid ZIP member header")
        namelen, extralen = struct.unpack_from("<HH", raw, 26)
        offset = 30 + namelen + extralen
        if len(raw) < offset + member.compress_size:
            raw = self.reader.read_range(first, first + offset + member.compress_size - 1)
        blob = raw[offset:offset + member.compress_size]
        if member.compress_type == 8:
            blob = zlib.decompress(blob, -15)
        elif member.compress_type != 0:
            raise ValueError("Unsupported official ZIP compression")
        if len(blob) != member.file_size or zlib.crc32(blob) != member.CRC:
            raise ValueError(f"ZIP CRC check failed for {name}")
        return blob

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def open_source(source):
    local = ROOT / SOURCES[source][1]
    return ZipFile(local) if local.exists() else RemoteArchive(source)


def ranged(url, first, last, total, target):
    headers = target.with_suffix(target.suffix + ".headers")
    pattern = fr"content-range: bytes {first}-{last}/{total}\s*$"
    for _ in range(3):
        if target.exists() and headers.exists() and target.stat().st_size == last - first + 1:
            if re.search(pattern, headers.read_text(), re.I | re.M):
                return target
        subprocess.run(["curl.exe", "-fLsS", "--max-time", "135", "--connect-timeout", "12",
                        "--range", f"{first}-{last}", "-D", str(headers), "-o", str(target), url],
                       check=False, capture_output=True)
    if (target.exists() and headers.exists() and target.stat().st_size == last - first + 1
            and re.search(pattern, headers.read_text(), re.I | re.M)):
        return target
    raise RuntimeError(f"Could not retrieve verified HTTP range {first}-{last}")


def acquire(source, workers):
    url, name, size = SOURCES[source]
    output = ROOT / name
    if output.exists() and output.stat().st_size == size:
        return output
    parts = ROOT / f"{source}_ranges"
    parts.mkdir(parents=True, exist_ok=True)
    chunk = 24 * 1024 ** 2

    def fetch(first):
        return ranged(url, first, min(first + chunk, size) - 1, size, parts / str(first))

    temporary = output.with_suffix(".partial")
    with ThreadPoolExecutor(max_workers=workers) as pool, temporary.open("wb") as stream:
        for part in pool.map(fetch, range(0, size, chunk)):
            with part.open("rb") as data:
                shutil.copyfileobj(data, stream)
    if temporary.stat().st_size != size:
        raise ValueError("Archive byte count differs from source")
    temporary.replace(output)
    print(f"Fetched {name}: {size} bytes", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=tuple(SOURCES))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=len(args.sources)) as pool:
        list(pool.map(lambda source: acquire(source, args.workers), args.sources))
