"""Download pinned CPU v3 external sources into the ignored cache."""

import argparse
import json
import subprocess

from psr.utils import ROOT, sha256


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()


def fetch(name, entry):
    target = ROOT / "cache/cpu_gate_v3_upstreams" / name
    target.mkdir(parents=True, exist_ok=True)
    if not (target / ".git").is_dir():
        git("init", target)
    try:
        head = git("-C", target, "rev-parse", "--verify", "HEAD")
    except subprocess.CalledProcessError:
        head = ""
    if head != entry["commit"]:
        git("-C", target, "fetch", "--depth", 1, entry["url"], entry["commit"])
        git("-C", target, "checkout", "--detach", "FETCH_HEAD")
    for name, expected in entry["files"].items():
        if sha256(target / name) != expected:
            raise ValueError(f"Source differs from pin: {target / name}")
    print(target.name, entry["commit"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-all", action="store_true")
    args = parser.parse_args()
    pins = json.loads((ROOT / "configs/cpu_gate_v3/upstreams.json").read_text())
    for name in pins if args.audit_all else ("policyflow", "flowdppo"):
        fetch(name, pins[name])


if __name__ == "__main__":
    main()
