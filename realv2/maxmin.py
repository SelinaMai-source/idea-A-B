"""Observed-group MaxMin-RLHF (Chakraborty et al., Algorithm 1) with LoRA PPO.

PRISM supplies group identity directly. Fit four separate Bradley-Terry rewards.
Choose the worst expected group at each on-policy update, then optimize a
clipped PPO objective with a learned token critic and reference KL penalty.
"""

import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from transformers import GenerationConfig

from . import cost, rewards
from .align import policy
from .core import tokenizer, write
from .pairs import prism, safety_pairs
from .protocol import directory, training_rows


def logp_v(model, critic, examples):
    seq = [p + y for p, y in examples]
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(z) for z in seq], batch_first=True, padding_value=0
    ).cuda()
    pos = torch.arange(x.shape[1], device=x.device)
    lengths = torch.tensor(list(map(len, seq)), device=x.device)[:, None]
    starts = torch.tensor([len(p) for p, y in examples], device=x.device)[:, None]
    mask = pos < lengths
    # The state before a sampled token produces both its probability and its value.
    target = (mask & (pos >= starts))[:, 1:]
    output = model(
        x, attention_mask=mask.long(), output_hidden_states=True, use_cache=False
    )
    v = critic(output.hidden_states[-1][:, :-1][target].float()).squeeze(-1)
    lp = -F.cross_entropy(
        output.logits[:, :-1][target].float(), x[:, 1:][target], reduction="none"
    )
    return lp, v


def rollout(model, tok, prompts, seed):
    with torch.no_grad(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        x = tok.pad({"input_ids": prompts}, padding=True, return_tensors="pt").to(
            "cuda"
        )
        eos = model.generation_config.eos_token_id
        config = GenerationConfig(
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            eos_token_id=eos,
            pad_token_id=tok.pad_token_id,
            max_new_tokens=128,
            use_cache=True,
        )
        seq = model.generate(**x, generation_config=config)[
            :, x.input_ids.shape[1] :
        ].tolist()
        return [
            y[: next((i + 1 for i, tok_id in enumerate(y) if tok_id in eos), len(y))]
            for y in seq
        ]


def train_ppo(cfg):
    path = directory(cfg)
    if (path / "trained.json").is_file():
        return
    data = training_rows(cfg["phase"])
    rng = np.random.default_rng(cfg["seed"])
    rng.shuffle(data)
    raw = {r["uid"]: r["prompt"] for r in prism("train")}
    raw.update({r["uid"]: r["prompt"] for r in safety_pairs()})
    rm = rewards.rewards(cfg["phase"])
    judge = cost.load()
    model = policy(cfg)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    tok = tokenizer()
    critic = torch.nn.Linear(model.config.hidden_size, 1).cuda()
    torch.nn.init.zeros_(critic.weight)
    torch.nn.init.zeros_(critic.bias)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": params, "lr": cfg["lr"]},
            {"params": critic.parameters(), "lr": 1e-4},
        ]
    )
    start = 0
    trace = []
    if (path / "ppo.pt").exists():
        obj = torch.load(path / "ppo.pt", map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, obj["adapter"])
        critic.load_state_dict(obj["critic"])
        opt.load_state_dict(obj["opt"])
        start, trace = obj["next"], obj["trace"]
    for i in range(start, len(data), 16):
        batch = data[i : i + 16]
        ps = [r["prompt_input_ids"] for r in batch]
        texts = [raw[r["uid"]] for r in batch]
        model.eval()
        ys = rollout(model, tok, ps, cfg["seed"] + i)
        answers = tok.batch_decode(ys, skip_special_tokens=True)
        scores = rewards.values(rm, texts, answers)
        worst = int(scores.mean(0).argmin())
        terminal = scores[:, worst] - cost.predict(judge, texts, answers)
        trace.append([i, worst, float(terminal.mean())])
        samples = list(zip(ps, ys, strict=True))
        buf = []
        with torch.no_grad():
            for j in range(0, len(batch), 2):
                part = samples[j : j + 2]
                old, v = logp_v(model, critic, part)
                with model.disable_adapter():
                    ref, _ = logp_v(model, critic, part)
                reward = -cfg["beta"] * (old - ref)
                returns = []
                offset = 0
                for k, (_, ans) in enumerate(part):
                    sub = reward[offset : offset + len(ans)].clone()
                    sub[-1] += float(terminal[j + k])
                    returns.append(sub.flip(0).cumsum(0).flip(0))
                    offset += len(ans)
                ret = torch.cat(returns)
                buf.append((part, old, ret, ret - v))
        advs = torch.cat([b[-1] for b in buf])
        model.train()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            for part, old, ret, adv in buf:
                lp, v = logp_v(model, critic, part)
                adv = (adv - advs.mean()) / (advs.std(unbiased=False) + 1e-6)
                ratio = torch.exp((lp - old).clamp(-15, 15))
                actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).sum()
                loss = (actor + 0.5 * (v - ret).square().sum()) / len(advs)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                params + list(critic.parameters()), 1.0, error_if_nonfinite=True
            )
            opt.step()
        if (i + 16) % 64 == 0 or i + 16 >= len(data):
            torch.save(
                {
                    "adapter": get_peft_model_state_dict(model),
                    "critic": critic.state_dict(),
                    "opt": opt.state_dict(),
                    "next": i + 16,
                    "trace": trace,
                },
                path / "ppo.partial",
            )
            (path / "ppo.partial").replace(path / "ppo.pt")
            print("MaxMin PPO", i + len(batch), "/", len(data), trace[-1], flush=True)
    model.save_pretrained(path / "adapter")
    write(path / "trained.json", {"step": 2 * len(trace), "trace": trace})
    torch.cuda.empty_cache()
