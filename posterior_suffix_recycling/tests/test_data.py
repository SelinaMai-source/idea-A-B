import numpy as np
from psr import data


def test_trajectory_split_and_window_boundaries(tmp_path, monkeypatch):
    folder = tmp_path / "data" / "can"
    folder.mkdir(parents=True)
    states = []
    actions = []
    lengths = []
    for episode in range(20):
        n = episode + 4
        lengths.append(n)
        states.append(np.full((n, 23), episode, dtype=np.float32))
        actions.append(np.full((n, 7), episode, dtype=np.float32))
    np.savez(
        folder / "train.npz",
        states=np.concatenate(states),
        actions=np.concatenate(actions),
        traj_lengths=lengths,
    )
    monkeypatch.setattr(data, "ROOT", tmp_path)
    train = data.Windows("can")
    val = data.Windows("can", "validation")
    assert not set(train.indices) & set(val.indices)
    for windows in [train, val]:
        for i in windows.indices:
            assert np.all(windows.actions[i : i + 4] == windows.actions[i])
    import json

    split = json.loads((tmp_path / "results/can_split.json").read_text())
    assert len(split["train"]) == 18 and len(split["validation"]) == 2
    assert not set(split["train"]) & set(split["validation"])
