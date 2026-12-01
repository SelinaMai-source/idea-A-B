"""Check pinned evidence and run parity on the actual upstream FPO surrogate."""

import ast
import json
import subprocess
from types import SimpleNamespace

import torch

from psr.algorithms import fpo
from psr.samplers.strict import ppo_loss
from psr.utils import ROOT, sha256
from psr.core_v4.common import OUT, write


def upstream_surrogate(path):
    code = ast.parse(path.read_text())
    clamp = next(
        node
        for node in code.body
        if isinstance(node, ast.FunctionDef) and node.name == "clamp_ste"
    )
    statements = []
    required = {"log_ratio", "ratio"}
    for node in ast.walk(code):
        if not isinstance(node, ast.Assign):
            continue
        if any(
            isinstance(target, ast.Name) and target.id in required
            for target in node.targets
        ):
            if any(
                isinstance(word, ast.Name)
                and word.id in {"old_cfm_loss_batch", "log_ratio", "clamp_ste"}
                for word in ast.walk(node.value)
            ):
                statements.append(node)
    assert len(statements) == 3
    ppo = next(
        node
        for node in ast.walk(code)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and ast.unparse(node.test) == "self.trust_region_mode == 'ppo'"
    )
    tree = ast.Module(
        body=[clamp, *sorted(statements, key=lambda n: n.lineno), *ppo.body[0:4]],
        type_ignores=[],
    )
    return compile(tree, str(path), "exec")


def measure(code, n):
    generator = torch.Generator().manual_seed(781114 + n)
    old = 0.6 + torch.rand(19, n, dtype=torch.float64, generator=generator)
    new = (
        old + torch.randn(19, n, dtype=torch.float64, generator=generator) * 0.42
    ).requires_grad_()
    a = torch.randn(19, dtype=torch.float64, generator=generator)
    context = dict(
        torch=torch,
        old_cfm_loss_batch=old,
        cfm_loss_batch=new,
        advantages_batch=a[:, None],
        self=SimpleNamespace(cfm_diff_clamp_max=3.0, clip_param=0.2),
    )
    exec(code, context)
    up = context["surrogate_loss"]
    adapter = ppo_loss(fpo.proxy(old, new).log(), a)
    dg = (
        torch.autograd.grad(up, new, retain_graph=True)[0]
        - torch.autograd.grad(adapter, new)[0]
    )
    return {
        "num_cfm_samples": n,
        "upstream_loss": float(up.detach()),
        "adapted_loss": float(adapter.detach()),
        "absolute_loss_difference": float((up - adapter).detach().abs()),
        "maximum_abs_gradient_difference": float(dg.abs().max()),
    }


def main():
    pinned = json.loads((ROOT / "configs/core_v4/upstreams.json").read_text())
    cache = ROOT / "cache/core_v4/audit"
    cache.mkdir(parents=True, exist_ok=True)
    reviewed = {}
    for name, (repo, commit, relative, expected) in pinned.items():
        url = f"https://raw.githubusercontent.com/{repo}/{commit}/{relative}"
        path = cache / f"{name}.py"
        if not path.exists():
            subprocess.run(["curl", "-fsSL", url, "-o", str(path)], check=True)
        if sha256(path) != expected:
            raise ValueError(f"Pin changed in {name}")
        reviewed[name] = {"source": url, "sha256": expected, "status": "CODE_REVIEWED"}
    code = upstream_surrogate(cache / "fpo.py")
    aligned, different = measure(code, 1), measure(code, 8)
    assert (
        aligned["maximum_abs_gradient_difference"] < 1e-14
        and aligned["absolute_loss_difference"] < 1e-14
    )
    assert different["maximum_abs_gradient_difference"] > 1e-4
    write(
        OUT / "source_audit.json",
        {
            "pins": reviewed,
            "FPO_common_single_draw": aligned,
            "FPO_per_sample_vs_repo_aggregated": different,
            "claim": "Core parity only in the shared single-draw unclamped region. Inherited CPU adapter differs at multiple CFM samples.",
        },
    )
    print("PASS pinned source and restricted FPO parity")


if __name__ == "__main__":
    main()
