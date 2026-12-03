"""Numerical and replay consistency checks on the real development data."""

import hashlib
from time import monotonic

import h5py
import numpy as np
import torch

from .bc import Trainer, clone_trainer, install_seed
from .common import C, read, source, write
from .experiment import anchor_file, pool, tag
from .prepare import expected_data_hashes
from .robot import Demonstrations, Environments, datasets
from .selection import Ledger, Trials, centered_group_metagradient, exponential_weights


def canonical_state_sha(a):
    return hashlib.sha256(np.asarray(a, dtype="<f8").reshape(-1).tobytes()).hexdigest()


def reset_checks(data, bank, backend):
    audit = {}
    for task, env in zip(data.tasks, bank.envs):
        idx = bank.pools["anchor"][0]
        # A replay checks observations, actions and termination predicates,
        # independently of the training optimizer or a policy RNG.
        runs = []
        for _ in range(2):
            traces = [env.reset(idx)]
            done = []
            for _ in range(8):
                obs, success, term = env.step(np.zeros(7))
                traces.append(obs)
                done.append((success, term))
            runs.append((np.stack(traces), done))
        np.testing.assert_array_equal(runs[0][0], runs[1][0])
        assert runs[0][1] == runs[1][1]
        assert runs[0][0].shape[-1] == data.dim
        train = set(data.details[task]["train_ids"])
        validation = set(data.details[task]["validation_ids"])
        assert not train & validation
        audit[task] = {
            "reset_id": idx,
            "repeated_steps_after_reset": 8,
            "exact_reset_replay": True,
            "raw_observation_dimension": data.dim,
            "train_validation_id_overlap": len(train & validation),
        }
        if backend == "libero_goal":
            (path,) = datasets(task, backend)
            files = data.details[task]["files"]
            assert (
                next(iter(files.values()))
                == expected_data_hashes()[path.name]["sha256"]
            )
            locked = {
                name: {canonical_state_sha(env.states[i]) for i in indices}
                for name, indices in bank.pools.items()
            }
            for name, hashes in locked.items():
                assert len(hashes) == len(
                    bank.pools[name]
                ), f"Repeated scene state in {task} {name}"
            assert not (
                locked["anchor"] & locked["probe"]
                or locked["anchor"] & locked["eval"]
                or locked["probe"] & locked["eval"]
            )
            with h5py.File(path) as f:
                demos = f["data"]
                initials = {canonical_state_sha(d["states"][0]) for d in demos.values()}
                for demo in demos.values():
                    obs = demo["obs"]
                    np.testing.assert_array_equal(
                        obs["ee_states"][()],
                        np.column_stack((obs["ee_pos"][()], obs["ee_ori"][()])),
                    )
            overlap = {name: len(hashes & initials) for name, hashes in locked.items()}
            assert not any(overlap.values())
            audit[task].update(
                {
                    "upstream_data_sha256_exact": True,
                    "pool_state_overlap": 0,
                    "demo_first_archived_state_exact_overlaps": overlap,
                    "official_init_bank_size": len(env.states),
                }
            )
    return audit


def run_verification(backend):
    start = monotonic()
    seed = C["development_seed"]
    install_seed(seed)
    data = Demonstrations(backend)
    bank = Environments(backend)
    try:
        checks = reset_checks(data, bank, backend)
        anchor = read(f"anchor_{tag('cpu', backend)}.json")
        step = anchor["selected_step"] or anchor["measurements"][-1]["step"]
        state = torch.load(
            anchor_file("cpu", backend, step), map_location="cpu", weights_only=False
        )
        a = clone_trainer(data, state, "cpu")
        b = Trainer(data, seed, "cpu")
        b.restore(state, restore_global=True)
        uniform = np.full(a.ngroups, 1 / a.ngroups)
        assert np.array_equal(
            exponential_weights(uniform, np.zeros(a.ngroups), C["adapted_aioli_step"]),
            uniform,
        )
        losses = []
        for _ in range(3):
            left = a.update(uniform)
            right = b.update(uniform)
            assert left == right
            losses.append(left)
        for key, value in a.policy.state_dict().items():
            torch.testing.assert_close(
                value, b.policy.state_dict()[key], atol=0, rtol=0
            )
        for first, second in zip(a.order[-3:], b.order[-3:]):
            assert first[0] == second[0]
            np.testing.assert_array_equal(first[1], second[1])
            np.testing.assert_array_equal(first[2], second[2])
        assert (
            a.optimizer.state_dict()["param_groups"]
            == b.optimizer.state_dict()["param_groups"]
        )
        for i, values in a.optimizer.state_dict()["state"].items():
            for key, val in values.items():
                torch.testing.assert_close(
                    val, b.optimizer.state_dict()["state"][i][key], atol=0, rtol=0
                )
        assert a.scheduler.state_dict() == b.scheduler.state_dict()
        del a, b
        trials = Trials(data, state, "cpu", pool(bank, "probe"), Ledger(120.0))
        epsilon = C["finite_weight_epsilon"]
        val_direct = trials.proxy_loss(uniform)
        assert val_direct == trials.proxy_loss(uniform)
        gradient = centered_group_metagradient(trials.proxy_loss, uniform, epsilon)
        half = centered_group_metagradient(trials.proxy_loss, uniform, epsilon / 2)
        coefficients = np.linspace(-1.0, 1.0, len(uniform))
        test = centered_group_metagradient(
            lambda w: float(np.square(w - coefficients).sum()), uniform, epsilon
        )
        analytic = (np.eye(len(uniform)) - uniform) @ (2 * (uniform - coefficients))
        np.testing.assert_allclose(test, analytic, rtol=1e-10, atol=1e-10)
        write(
            f"verification_cpu_{backend}.json",
            {
                "status": "PASS",
                "checks": checks,
                "anchor_step": step,
                "resume_exact": True,
                "resume_updates": len(losses),
                "resume_losses": losses,
                "aioli_uniform_zero_response_exact": True,
                "central_difference_quadratic_exact": True,
                "metagrad_weighted_bc_proxy_replay_exact": True,
                "metagrad_updates": C["K"],
                "metagrad_epsilon": epsilon,
                "metagrad_full": gradient.tolist(),
                "metagrad_half": half.tolist(),
                "metagrad_group_rank_matches_at_half_step": bool(
                    np.array_equal(np.argsort(gradient), np.argsort(half))
                ),
                "metagrad_max_abs_change_at_half_step": float(
                    np.max(np.abs(gradient - half))
                ),
                "metagrad_paid_seconds": trials.ledger.elapsed(),
                "end_to_end_seconds": monotonic() - start,
                "source_sha256": source(),
                "split_sha256": data.fingerprint,
            },
        )
    finally:
        bank.close()
