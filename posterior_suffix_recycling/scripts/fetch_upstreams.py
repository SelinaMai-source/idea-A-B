"""Fetch only audited SHAs, never execute Git HEAD."""

import json
import subprocess
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "dppo": (
        "https://github.com/irom-princeton/dppo.git",
        "cc7234ad7ff39a8f32de3af903606723a16f0648",
        "ICLR 2025",
        "https://proceedings.iclr.cc/paper_files/paper/2025/hash/c0749c39aaff9e9e4c91f7118bf21b1e-Abstract-Conference.html",
    ),
    "reinflow": (
        "https://github.com/ReinFlow/ReinFlow.git",
        "e722e151bed767f3ffef47527cf697f2358af55d",
        "NeurIPS 2025",
        "https://proceedings.neurips.cc/paper_files/paper/2025/hash/98d6f928497d9eaad9f320fb2db3040d-Abstract-Conference.html",
    ),
    "fpo": (
        "https://github.com/akanazawa/fpo.git",
        "418c2554f7cd22d52e14c07d951280929d73bf2f",
        "ICLR 2026",
        "https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d43cc5692bf68944ee7cd31b97d0c11-Abstract-Conference.html",
    ),
}


def main():
    records = {}
    for name, (url, sha, venue, paper) in SOURCES.items():
        p = ROOT / "cache" / name
        if not (p / ".git").exists():
            p.mkdir(parents=True, exist_ok=True)
            for args in [
                ["init", "-q"],
                ["remote", "add", "origin", url],
                ["fetch", "--depth", "1", "origin", sha],
                ["checkout", "-q", "--detach", sha],
            ]:
                subprocess.run(["git", "-C", str(p), *args], check=True)
        assert (
            subprocess.check_output(
                ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
            ).strip()
            == sha
        )
        licenses = list(p.glob("*LICENSE*")) + list(p.glob("*LICENCE*"))
        for lic in licenses:
            shutil.copyfile(lic, ROOT / "licenses" / f"{name}-{lic.name}")
        records[name] = {
            "url": url,
            "commit": sha,
            "requested_branch": "release" if name == "reinflow" else None,
            "venue": venue,
            "paper": paper,
            "license_files": [x.name for x in licenses],
            "license_note": "No repository license found at pinned commit; no bulk vendoring of FPO. Formula adaptation and parity executes local original source."
            if not licenses
            else "Retained under licenses/",
            "files": {
                str(f.relative_to(p)): hashlib.sha256(f.read_bytes()).hexdigest()
                for f in p.rglob("*.py")
                if ".git" not in f.parts
            },
        }
    records["ccf"] = {
        "version": "2022 (sixth edition), explicitly frozen for this audit",
        "source": "https://www.ccf.org.cn/Academic_Evaluation/AI/",
        "NeurIPS": "A",
        "ICLR": "not listed in frozen 2022 edition; do not label ICLR CCF-A under this version",
        "verification": "official page returned HTTP 405; 2022 catalog cross-check via https://ccf.atom.im/v6/; PDF fetch timed out; later editions not assumed",
    }
    import robomimic
    from importlib.metadata import version

    env_source = Path(robomimic.__file__).parent / "envs/env_robosuite.py"
    assert version("robomimic") == "0.4.0"
    sha = "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"
    license_path = ROOT / "licenses/robomimic-LICENSE"
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            "30",
            f"https://raw.githubusercontent.com/ARISE-Initiative/robomimic/{sha}/LICENSE",
            "-o",
            str(license_path),
        ],
        check=True,
    )
    records["robomimic"] = {
        "url": "https://github.com/ARISE-Initiative/robomimic",
        "commit": sha,
        "version": version("robomimic"),
        "archive": f"https://github.com/ARISE-Initiative/robomimic/archive/{sha}.tar.gz",
        "env_wrapper_sha256": hashlib.sha256(env_source.read_bytes()).hexdigest(),
        "license": str(license_path.relative_to(ROOT)),
        "reason": "Pinned official v0.4.0 handles native MuJoCo without unconditional mujoco_py import; no floating Git HEAD.",
    }
    (ROOT / "third_party.lock.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
