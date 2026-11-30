"""Verify pinned source and replay the upstream algorithm kernels."""

import ast
import json
from typing import Tuple, Dict
from types import SimpleNamespace

import torch

from psr.models.flow import Actor
from psr.utils import ROOT, sha256
from . import baselines
from .common import C, rng, write


def load_pins():
    return json.loads((ROOT / "configs/cpu_gate_v3/upstreams.json").read_text())


def get_function(path, name, ns, class_name=None):
    root = ast.parse(path.read_text())
    body = root.body
    if class_name:
        body = next(
            node.body
            for node in body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
    fun = next(
        node for node in body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    code = ast.fix_missing_locations(ast.Module(body=[fun], type_ignores=[]))
    exec(compile(code, str(path), "exec"), ns)
    return ns[name]


def compare(y, x, params):
    grad_y = torch.autograd.grad(y, params, retain_graph=True)
    grad_x = torch.autograd.grad(x, params)
    torch.testing.assert_close(y, x, atol=2e-7, rtol=2e-7)
    errors = []
    for a, b in zip(grad_y, grad_x):
        torch.testing.assert_close(a, b, atol=2e-7, rtol=2e-7)
        errors.append(float((a - b).abs().max()))
    return {
        "loss_abs_error": float((y - x).detach().abs()),
        "gradient_max_abs_error": max(errors),
    }


def execute():
    pins = load_pins()
    base = ROOT / "cache/cpu_gate_v3_upstreams"
    for name, meta in pins.items():
        if name not in ("policyflow", "flowdppo"):
            continue
        for relative, expected in meta["files"].items():
            assert sha256(base / name / relative) == expected, relative
    uni = base / "flowdppo/unirl/algorithms"
    ns = {"torch": torch, "Tuple": Tuple, "Dict": Dict}
    get_function(uni / "base.py", "gaussian_kl_div", ns)
    native = get_function(uni / "flowdppo.py", "flowdppo_kl_adv_loss", ns)
    gen = rng(558813)
    means = torch.randn(12, 4, 4, 2, generator=gen, dtype=torch.float64)
    new = (
        means + 0.04 * torch.randn(means.shape, generator=gen, dtype=torch.float64)
    ).requires_grad_(True)
    sigma = torch.tensor([0.05, 0.06, 0.07, 0.08], dtype=torch.float64)
    y = means + 0.06 * torch.randn(means.shape, generator=gen, dtype=torch.float64)
    from psr.samplers.strict import normal_logp

    old_lp = normal_logp(y, means, sigma[None, :, None, None]).flatten(2).sum(2)
    new_lp = normal_logp(y, new, sigma[None, :, None, None]).flatten(2).sum(2)
    advantage = torch.randn((12, 4), generator=gen, dtype=torch.float64)
    official, metrics = native(
        new_logp=new_lp,
        old_logp=old_lp,
        new_means=new,
        old_means=means,
        advantages=advantage,
        sigma_t=sigma,
        kl_mask_threshold=0.01,
    )
    implementation, mask = baselines.flowdppo_loss(
        new_lp, old_lp, new, means, advantage, sigma, 0.01
    )
    flow = compare(official.mean(), implementation, (new,))
    flow["mask_abs_error"] = abs(
        float(mask.float().mean() - metrics["masked_fraction"])
    )
    assert flow["mask_abs_error"] == 0.0

    pflow = base / "policyflow/policyflow/policyflow_torch"
    path = pflow / "modules/flow/flow.py"
    namespace = {
        "torch": torch,
        "at_least_ndim": lambda x, n: x.reshape(-1, *([1] * (n - x.ndim))),
    }
    native_variation = get_function(
        path, "compute_flow_variation", namespace, "ContinuousNormalizingFlow"
    )
    native_sample = get_function(path, "sample", namespace, "ContinuousNormalizingFlow")
    torch.manual_seed(337)
    old = Actor(2, H=4, action_dim=2, hidden_dims=(64, 64)).requires_grad_(False)
    new = Actor(2, H=4, action_dim=2, hidden_dims=(64, 64))
    model = baselines.PolicyFlow(new)
    n = 12
    obs = torch.rand(n, 2, generator=gen)
    x0 = torch.randn(n, 4, 2, generator=gen)
    times = torch.arange(21, dtype=torch.float32) / 20
    stub = SimpleNamespace(
        device="cpu",
        using_ema=False,
        sample_steps=10,
        sample_step_schedule=[i / 10 for i in range(11)],
        time_steps_tensor=times,
        interpolation_type="rectified_flow",
        model={"condition": torch.nn.Identity(), "flow": new, "variance": model},
        model_last={"condition": torch.nn.Identity(), "flow": old},
    )
    with torch.no_grad():
        endpoint, std = native_sample(stub, x0, obs, n)
        own = baselines.midpoint(new, x0, obs)
        torch.testing.assert_close(endpoint, own)
        sampler_error = float((endpoint - own).abs().max())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5403)
        official, official_std = native_variation(stub, endpoint, obs, x0)
        idx = torch.randint(21, (n,), generator=rng(5403))
    variation = baselines.flow_variation(new, old, obs, x0, endpoint, times[idx])
    torch.testing.assert_close(variation, official)
    delta = 0.08 * torch.randn(x0.shape, generator=gen)
    old_std = torch.full_like(delta, 0.10)
    sampled_advantages = torch.randn((n,), generator=gen)
    normal = torch.distributions.Normal
    old_log = normal(torch.zeros_like(delta), old_std).log_prob(delta).flatten(1).sum(1)
    logp = normal(official, official_std).log_prob(delta).flatten(1).sum(1)
    agent = pflow / "agents/policyflow/policyflow.py"
    tree = ast.parse(agent.read_text())
    klass = next(
        x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "PolicyFlow"
    )
    update = next(
        x for x in klass.body if isinstance(x, ast.FunctionDef) and x.name == "update"
    )
    names = {"ratio", "surrogate", "surrogate_clipped", "policy_loss"}
    nodes = [
        x
        for x in ast.walk(update)
        if isinstance(x, ast.Assign)
        and isinstance(x.targets[0], ast.Name)
        and x.targets[0].id in names
    ]
    source = ast.fix_missing_locations(
        ast.Module(body=sorted(nodes, key=lambda x: x.lineno), type_ignores=[])
    )
    local = {
        "torch": torch,
        "actions_log_prob_new": logp,
        "sampled_delta_actions_log_prob": old_log,
        "self": SimpleNamespace(_ratio_clip=C["clip"]),
        "sampled_advantages": sampled_advantages,
    }
    exec(compile(source, str(agent), "exec"), local)
    loss, _ = baselines.policyflow_loss(
        delta, old_std, model.std, variation, sampled_advantages
    )
    pf = compare(local["policy_loss"], loss, tuple(model.parameters()))
    pf["sampler_path_max_abs_error"] = sampler_error
    write(
        "upstream_parity.json",
        dict(
            status="PASS",
            PolicyFlow=pf,
            Flow_DPPO=flow,
            pins={k: v["commit"] for k, v in pins.items()},
        ),
    )
