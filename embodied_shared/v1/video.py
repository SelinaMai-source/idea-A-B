"""Read an official MMToM archive one episode at a time. Never deserialize remote pickles."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile

import requests

from .long import BASE, save

URL = "http://virtual-home.org/release/MMToMQA/benchmark.zip"


class RangeArchive(io.RawIOBase):
    def __init__(self, url=URL, block_size=8 * 1024**2):
        self.session = requests.Session()
        self.url, self.pos, self.block_size = url, 0, block_size
        with self._get(0, 0) as r:
            match = re.fullmatch(r"bytes 0-0/(\d+)", r.headers.get("Content-Range", ""))
            if not match:
                raise IOError("Server does not give a valid range")
            self.length = int(match[1])
            self.version = r.headers.get("ETag") or r.headers.get("Last-Modified")
            if not self.version:
                raise IOError("No stable archive version")
        self.block = lru_cache(maxsize=4)(self._block)

    def _get(self, start, end):
        r = self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(15, 90),
        )
        if r.status_code != 206:
            r.close()
            raise IOError(f"Range unavailable, HTTP {r.status_code}")
        return r

    def _block(self, index):
        start = self.block_size * index
        end = min(start + self.block_size, self.length) - 1
        with self._get(start, end) as r:
            if (
                r.headers.get("Content-Range") != f"bytes {start}-{end}/{self.length}"
                or (r.headers.get("ETag") or r.headers.get("Last-Modified"))
                != self.version
            ):
                raise IOError("Archive or byte range changed")
            data = r.raw.read(end - start + 2)
            if len(data) != end - start + 1:
                raise IOError("Invalid byte count")
            return data

    def close(self):
        self.session.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = {0: 0, 1: self.pos, 2: self.length}[whence] + offset
        if pos < 0:
            raise IOError("Negative offset")
        self.pos = pos
        return self.pos

    def read(self, size=-1):
        remaining = self.length - self.pos
        if size >= 0:
            remaining = min(remaining, size)
        chunks = []
        while remaining > 0:
            idx, start = divmod(self.pos, self.block_size)
            chunk = self.block(idx)[start : start + remaining]
            chunks.append(chunk)
            remaining -= len(chunk)
            self.pos += len(chunk)
        return b"".join(chunks)


def episodes(archive, required, temp, process, completed=()):
    """Check names, free space and ZIP CRC before calling the per-episode consumer."""
    index = defaultdict(dict)
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        name = PurePosixPath(entry.filename)
        if name.is_absolute() or ".." in name.parts or "\\" in entry.filename:
            raise ValueError("Invalid archive path")
        match = re.search(r"(?:^|/)task_(\d+)/(.+)$", name.as_posix())
        if match:
            number = int(match[1])
            if match[2] in index[number]:
                raise ValueError("Duplicate member")
            index[number][match[2]] = entry
    if set(required) - index.keys():
        raise ValueError("Missing benchmark episodes")
    for number in sorted(set(required) - set(completed)):
        members = index[number]
        if "frame_intervals.pik" not in members or not any(
            re.fullmatch("script/0/Action_[0-9]+_0_normal.png", s) for s in members
        ):
            raise ValueError("Missing frame index or frames")
        if (
            sum(f.file_size for f in members.values())
            > shutil.disk_usage(temp).free - 1024**3
        ):
            raise OSError("Not enough room for this episode")
        with tempfile.TemporaryDirectory(dir=temp) as subdir:
            task = Path(subdir) / f"task_{number}"
            for relative, entry in sorted(
                members.items(), key=lambda x: x[1].header_offset
            ):
                dst = task / relative
                dst.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry) as src, dst.open("xb") as out:
                    shutil.copyfileobj(src, out)
            process(number, task)


def audit_video():
    questions = (
        (BASE / "repos/MMToM-QA/Benchmark/questions.json").read_text().splitlines()
    )
    required = {int(json.loads(line)["episode"]) for line in questions}
    with RangeArchive() as stream, zipfile.ZipFile(stream) as archive:
        key = hashlib.sha256(
            f"{URL}|{stream.version}|{stream.length}".encode()
        ).hexdigest()
        output = BASE / "artifacts/mm" / key
        output.mkdir(parents=True, exist_ok=True)
        completed = {int(p.stem) for p in output.glob("*.json")}

        def record(number, task):
            frames = sorted((task / "script/0").glob("Action_*_0_normal.png"))
            save(
                output / f"{number}.json",
                dict(
                    episode=number,
                    frames=len(frames),
                    version=stream.version,
                    archive_bytes=stream.length,
                    stage="inventory_only",
                ),
            )

        episodes(archive, required, output, record, completed)


if __name__ == "__main__":
    audit_video()
