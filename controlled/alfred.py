import json, libarchive
from .base import *
from embodied_shared.data import records


def raw_alfred():
    target = CACHE / "alfred_traces.json"
    if target.exists():
        return load(target)
    out = {}
    with libarchive.file_reader(str(BASE / "datasets/alfred/json.7z")) as archive:
        for entry in archive:
            if not entry.pathname.endswith("/traj_data.json"):
                continue
            parts = entry.pathname.split("/")
            if parts[1] not in ("train", "valid_seen", "valid_unseen"):
                continue
            obj = json.loads(b"".join(entry.get_blocks()))
            out[parts[-2]] = [
                a["api_action"]["action"] for a in obj["plan"]["low_actions"]
            ]
    save(target, out)
    return out


def prepare():
    paths = raw_alfred()
    d = records("alfred")
    for split, rows in d.items():
        check(
            [r[0] for r in rows] == list(features("full", split)[3]),
            "ALFRED cache order",
        )
        print(split, len(rows), sum(len(paths[r[0]]) >= 25 for r in rows), flush=True)
    save(CACHE / "alfred.json", d)


if __name__ == "__main__":
    prepare()
