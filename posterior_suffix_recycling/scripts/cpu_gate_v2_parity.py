"""Replay pinned FPO's stochastic sampler on a shared tiny actor."""

import json
import torch

from parity import method
from psr.algorithms import fpo
from psr.cpu_gate.learn import actor
from psr.utils import ROOT, json_write, sha256


def main():
    torch.set_num_threads(1)
    torch.manual_seed(5033)
    relative = "gridworld/models/diffusion_policy.py"
    pinned = ROOT / "cache/fpo" / relative
    expected = json.loads((ROOT / "third_party.lock.json").read_text())["fpo"]["files"][
        relative
    ]
    assert sha256(pinned) == expected
    source = method(pinned, "DiffusionPolicy", "sample_action_with_info")
    model = actor("T1").double().eval()
    # The pinned sampler forms float32 initial noise and time tensors on CPU.
    model = model.float()
    obs = torch.rand(1, 4)

    class Bridge:
        device = "cpu"
        num_steps = 10
        out_dim = 8
        fixed_noise_inference = False

        def __call__(self, value):
            return model(
                value[:, 4:12].reshape(-1, 4, 2), value[:, 12], value[:, :4]
            ).flatten(1)

        def compute_cfm_loss(self, state, action, eps, time):
            return fpo.cfm(
                model,
                state,
                action.reshape(-1, 4, 2),
                eps.reshape(-1, 4, 2),
                time.reshape(-1, 1, 1),
            )

    rows = []
    with torch.no_grad():
        for seed in (71712, 71713, 71714):
            torch.manual_seed(seed)
            up, trace, _, _, _ = source(Bridge(), obs, num_train_samples=50)
            adapter = fpo.sample(
                model, obs, torch.Generator().manual_seed(seed), steps=10
            )
            torch.testing.assert_close(up.reshape(4, 2), adapter[0])
            rows.append(
                dict(
                    seed=seed,
                    max_abs_difference=float(
                        (up.reshape(4, 2) - adapter[0]).abs().max()
                    ),
                    upstream_ode_steps=trace.shape[1] - 1,
                )
            )
    assert len({tuple(row.values()) for row in rows}) == len(rows)
    first = fpo.sample(model, obs, torch.Generator().manual_seed(71712))
    second = fpo.sample(model, obs, torch.Generator().manual_seed(71713))
    zero = fpo.sample(model, obs, torch.Generator().manual_seed(71712), zero_noise=True)
    assert not torch.equal(first, second) and not torch.equal(first, zero)
    out = ROOT / "results/cpu_gate_v2/sampler_parity.json"
    json_write(
        out,
        dict(
            status="PASS",
            source_path=relative,
            source_sha256=expected,
            evaluated_seeds=rows,
            stochastic_deployment=True,
            zero_noise_diagnostic=True,
        ),
    )


if __name__ == "__main__":
    main()
