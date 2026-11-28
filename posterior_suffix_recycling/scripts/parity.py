"""Execute fixed upstream AST methods in isolation, without mixing model packages.
Adapters are compared on identical fixed inputs, including gradients of core losses.
This verifies core ports, not full upstream training reproduction.
"""

import ast
import types
import math
import json
import logging
import torch
import torch.nn.functional as F
from torch.distributions import Normal
from psr.utils import ROOT, json_write, sha256
from psr.algorithms import fpo, reinflow, dppo
from psr.models.flow import Actor


def method(path, cls, name):
    tree = ast.parse(path.read_text())
    node = next(
        n
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == cls
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    node.decorator_list = []
    mod = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    ns = {
        "torch": torch,
        "F": F,
        "math": math,
        "Normal": Normal,
        "Tensor": torch.Tensor,
        "log": logging.getLogger("parity"),
        "extract": lambda a, t, shape: a.gather(-1, t).reshape(
            len(t), *((1,) * (len(shape) - 1))
        ),
    }
    exec(compile(mod, str(path), "exec"), ns)
    return ns[name]


def compare(name, a, b, param, out):
    ga = torch.autograd.grad(a, param, retain_graph=True)
    gb = torch.autograd.grad(b, param, retain_graph=True)
    le = float((a - b).abs().max())
    ge = max(float((x - y).abs().max()) for x, y in zip(ga, gb))
    torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-7)
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=5e-4, atol=3e-6)
    out[name] = {
        "loss_max_abs_error": le,
        "gradient_max_abs_error": ge,
        "status": "PASSED",
    }


def main(output=None):
    torch.set_num_threads(4)
    torch.manual_seed(29)
    out = {}
    # Actual FPO compute_cfm_loss method, with identical shared actor in both evaluations.
    path = ROOT / "cache/fpo/gridworld/models/diffusion_policy.py"
    fun = method(path, "DiffusionPolicy", "compute_cfm_loss")
    actor = Actor(hidden=16).double()
    B = 9
    o = torch.randn(B, 23, dtype=torch.float64)
    a = torch.randn(B, 4, 7, dtype=torch.float64)
    e = torch.randn_like(a)
    t = torch.rand(B, 1, 1, dtype=torch.float64)

    class Bridge:
        def __call__(self, inp):
            return actor(
                inp[:, 23:51].reshape(-1, 4, 7), inp[:, -1], inp[:, :23]
            ).flatten(1)

    upstream = fun(Bridge(), o, a.flatten(1), e.flatten(1), t.flatten(1)).mean()
    adapt = fpo.cfm(actor, o, a, e, t).mean()
    compare("fpo_CFM", upstream, adapt, tuple(actor.parameters()), out)
    # Execute exact proxy statements in original FPO.learn AST.
    p = ROOT / "cache/fpo/gridworld/models/fpo.py"
    tree = ast.parse(p.read_text())
    learn = next(
        n
        for c in tree.body
        if isinstance(c, ast.ClassDef) and c.name == "FPO"
        for n in c.body
        if isinstance(n, ast.FunctionDef) and n.name == "learn"
    )
    nodes = []
    for n in ast.walk(learn):
        if (
            isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id
            in ["cfm_difference", "rho_s", "surr1", "surr2", "actor_loss"]
        ):
            if n.targets[0].id == "actor_loss" and isinstance(n.value, ast.BinOp):
                continue
            nodes.append(n)
    nodes.sort(key=lambda n: n.lineno)
    new = torch.randn(5, 50, dtype=torch.float64, requires_grad=True)
    old = torch.randn_like(new)
    adv = torch.randn(5, dtype=torch.float64)
    ns = {
        "torch": torch,
        "flat_init_loss": old.flatten(),
        "cfm_loss": new.flatten(),
        "B": 5,
        "N": 50,
        "mini_adv": adv,
        "self": types.SimpleNamespace(clip=0.2),
    }
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(p),
            "exec",
        ),
        ns,
    )
    rho = fpo.proxy(old, new)
    ad = -torch.minimum(rho * adv, rho.clamp(0.8, 1.2) * adv).mean()
    compare("fpo_PPO_proxy", ns["actor_loss"], ad, (new,), out)
    # Official DPPO full loss, replacing only network density query and critic with fixed-input stubs.
    p = ROOT / "cache/dppo/model/diffusion/diffusion_ppo.py"
    fun = method(p, "PPODiffusion", "loss")
    B = 20
    new = torch.randn(B, 4, 7, dtype=torch.float64, requires_grad=True) * 2
    old = torch.randn_like(new) * 2
    adv = torch.randn(B, dtype=torch.float64)
    inds = torch.arange(B) % 10
    stub = types.SimpleNamespace(
        norm_adv=True,
        clip_advantage_lower_quantile=0.0,
        clip_advantage_upper_quantile=1.0,
        gamma_denoising=0.99,
        ft_denoising_steps=10,
        device="cpu",
        clip_ploss_coef_base=0.001,
        clip_ploss_coef=0.01,
        clip_ploss_coef_rate=3,
        clip_vloss_coef=None,
        critic=lambda obs: torch.zeros(B, dtype=torch.float64),
        get_logprobs_subsample=lambda *args, **kw: (
            new,
            torch.ones(B, dtype=torch.float64),
        ),
    )
    up = fun(
        stub,
        {},
        None,
        None,
        inds,
        torch.zeros(B),
        torch.zeros(B),
        adv.clone(),
        old,
        use_bc_loss=False,
        reward_horizon=2,
    )[0]
    ad = dppo.loss(new, old, adv.clone(), inds, K=2)[0]
    compare("dppo_actor_loss", up, ad, (new,), out)
    # ReinFlow full loss including upstream advantage normalization and logprob clamps.
    p = ROOT / "cache/reinflow/model/flow/ft_ppo/ppoflow.py"
    fun = method(p, "PPOFlow", "loss")
    new = torch.linspace(-2, 2, B, dtype=torch.float64, requires_grad=True)
    old = torch.linspace(-1.5, 1.5, B, dtype=torch.float64)
    adv = torch.randn(B, dtype=torch.float64)
    stub = types.SimpleNamespace(
        logprob_min=-1.0,
        logprob_max=1.0,
        clip_ploss_coef=0.01,
        clip_vloss_coef=None,
        critic=lambda obs: torch.zeros(B, dtype=torch.float64),
        get_logprobs=lambda *args, **kw: (
            new,
            torch.zeros(B, dtype=torch.float64),
            torch.ones(()),
        ),
    )
    up = fun(
        stub,
        {},
        None,
        torch.zeros(B),
        torch.zeros(B),
        adv.clone(),
        old,
        use_bc_loss=False,
        verbose=False,
    )[0]
    ad = reinflow.loss(new, old, adv)[0]
    compare("reinflow_actor_loss", up, ad, (new,), out)
    # The real upstream joint logprob/entropy code, and gradients w.r.t policy + learned noise.
    policy = reinflow.ReinFlow(Actor(hidden=16)).double()
    o = torch.randn(7, 23, dtype=torch.float64)
    z = torch.randn(7, 5, 4, 7, dtype=torch.float64)

    class NoisyBridge:
        def forward(self, z, t, cond, *args, **kw):
            v, s = policy.velocity_std(z, t, cond["state"])
            return v, s.flatten(1)

    stub = types.SimpleNamespace(
        device="cpu",
        inference_steps=4,
        horizon_steps=4,
        action_dim=7,
        actor_ft=NoisyBridge(),
        denoised_clip_value=1.0,
        act_dim_total=28,
        logprob_debug_recalculate=False,
    )
    fun = method(p, "PPOFlow", "get_logprobs")
    up_lp, up_ent, _ = fun(
        stub,
        {"state": o},
        z,
        get_entropy=True,
        normalize_denoising_horizon=True,
        normalize_act_space_dimension=True,
        verbose_entropy_stats=False,
        account_for_initial_stochasticity=True,
    )
    ad_lp, ad_ent = policy.logprob_entropy(o, z)
    compare(
        "reinflow_logprob_entropy",
        up_lp.mean() + 0.03 * up_ent.mean(),
        ad_lp.mean() + 0.03 * ad_ent.mean(),
        tuple(policy.parameters()),
        out,
    )
    # Official DDPM posterior mean, including frozen base / fine-tuned step split.
    model = dppo.DPPO(Actor(hidden=16)).double()
    obs = torch.randn(12, 23, dtype=torch.float64)
    z = torch.randn(12, 4, 7, dtype=torch.float64)
    timesteps = torch.tensor([0, 1, 3, 5, 8, 9, 10, 12, 14, 16, 18, 19])

    class DiffusionBridge:
        def __init__(self, network):
            self.network = network

        def __call__(self, z, t, cond):
            return self.network(z, t, cond["state"])

    stub = types.SimpleNamespace(
        actor=DiffusionBridge(model.base),
        actor_ft=DiffusionBridge(model.policy),
        use_ddim=False,
        ft_denoising_steps=10,
        predict_epsilon=True,
        sqrt_recip_alphas_cumprod=(1 / model.ac).sqrt(),
        sqrt_recipm1_alphas_cumprod=(1 / model.ac - 1).sqrt(),
        ddpm_mu_coef1=model.c1,
        ddpm_mu_coef2=model.c2,
        ddpm_logvar_clipped=model.var.log(),
        denoised_clip_value=1.0,
    )
    path = ROOT / "cache/dppo/model/diffusion/diffusion_vpg.py"
    fun = method(path, "VPGDiffusion", "p_mean_var")
    up_mu, up_logvar, _ = fun(stub, z, timesteps, {"state": obs})
    ad_mu, ad_std = model.mean_std(z, timesteps, obs)
    torch.testing.assert_close(up_logvar.mul(0.5).exp().clamp(min=0.1), ad_std)
    compare(
        "dppo_DDPM_mean",
        up_mu.square().mean(),
        ad_mu.square().mean(),
        tuple(model.policy.parameters()),
        out,
    )
    out["source_sha256"] = {
        str(p.relative_to(ROOT)): sha256(p)
        for p in [
            ROOT / "cache/dppo/model/diffusion/diffusion_ppo.py",
            ROOT / "cache/reinflow/model/flow/ft_ppo/ppoflow.py",
            ROOT / "cache/fpo/gridworld/models/fpo.py",
            ROOT / "cache/fpo/gridworld/models/diffusion_policy.py",
        ]
    }
    json_write(output or ROOT / "results/parity.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output")
    main(parser.parse_args().output)
