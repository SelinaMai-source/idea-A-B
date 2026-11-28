"""Load DPPO-preprocessed MH lowdim data without renormalizing it."""

import numpy as np
import torch
from psr.utils import ROOT, json_write, sha256

KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]


class Windows:
    def __init__(self, task, partition="train", H=4):
        p = ROOT / "data" / task
        sources = []
        states = []
        actions = []
        lengths = []
        for name in ["train.npz", "val.npz"]:
            f = p / name
            if not f.exists():
                continue
            d = np.load(f, allow_pickle=False)
            if not {"states", "actions", "traj_lengths"}.issubset(d.files):
                raise ValueError(f"Invalid npz: {f}")
            n = d["traj_lengths"].astype(int)
            assert n.sum() == len(d["states"]) == len(d["actions"]) and (n > 0).all()
            assert d["states"].shape[1:] == (23,) and d["actions"].shape[1:] == (7,)
            assert np.isfinite(d["states"]).all() and np.isfinite(d["actions"]).all()
            sources.extend([f"{name}:trajectory_{i}" for i in range(len(n))])
            states.append(d["states"])
            actions.append(d["actions"])
            lengths.extend(n.tolist())
        if not states:
            raise FileNotFoundError(f"DPPO MH data missing: {p}")
        self.states = np.concatenate(states).astype("float32")
        self.actions = np.concatenate(actions).astype("float32")
        self.lengths = np.array(lengths)
        perm = np.random.default_rng(20261128).permutation(len(sources))
        n = int(0.9 * len(sources))
        split = {
            "split_seed": 20261128,
            "train": [sources[i] for i in perm[:n]],
            "validation": [sources[i] for i in perm[n:]],
            "note": "Trajectory IDs refer to positions in pinned DPPO preprocessed archives; upstream did not retain original HDF5 demo IDs. Upstream train/val archives combined before our fixed split.",
        }
        ids = set(split["train" if partition == "train" else "validation"])
        self.indices = []
        start = 0
        for name, T in zip(sources, lengths):
            if name in ids:
                self.indices.extend(range(start, start + T - H + 1))
            start += T
        self.indices = np.array(self.indices)
        self.H = H
        json_write(ROOT / "results" / f"{task}_split.json", split)

    def sample(self, batch, rng, device):
        idx = rng.choice(self.indices, size=batch)
        return torch.tensor(self.states[idx], device=device), torch.tensor(
            self.actions[idx[:, None] + np.arange(self.H)[None, :]], device=device
        )


def audit(task):
    w = Windows(task)
    v = Windows(task, "validation")
    p = ROOT / "data" / task
    norm = np.load(p / "normalization.npz", allow_pickle=False)
    assert norm["obs_min"].shape == (23,) and norm["action_min"].shape == (7,)
    assert all(np.isfinite(norm[k]).all() for k in norm.files)
    result = {
        "task": task,
        "source": "DPPO pinned script/download_url.py: MH lowdim branch",
        "files": {f.name: sha256(f) for f in p.glob("*.npz")},
        "trajectories": len(w.lengths),
        "transitions": int(w.lengths.sum()),
        "length_min": int(w.lengths.min()),
        "length_max": int(w.lengths.max()),
        "length_mean": float(w.lengths.mean()),
        "obs_dim": 23,
        "action_dim": 7,
        "obs_keys": KEYS,
        "train_windows": len(w.indices),
        "validation_windows": len(v.indices),
        "H": 4,
        "normalization": {k: norm[k].tolist() for k in norm.files},
        "normalization_origin": "Upstream fixed min/max over original demonstrations, not fitted on this train split. NPZ states/actions already normalized; never normalize them again.",
        "env_metadata": __import__("json").loads(
            (ROOT / "configs" / f"{task}_env.json").read_text()
        ),
        "episode_boundary": "Only start<=episode_end-H; no cross-episode windows.",
    }
    json_write(ROOT / "results" / f"{task}_data_audit.json", result)
    return result
