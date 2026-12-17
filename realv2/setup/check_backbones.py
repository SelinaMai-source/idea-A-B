"""Preflight real training inputs without estimating any benchmark endpoint."""

import gc

import torch

from realv2.core import chat, qwen, tokenizer
from realv2.panel import memory, reflection, stop


@torch.inference_mode()
def check_text():
    net, tok = stop.vl()
    for source in ("cook", "meld"):
        x, _ = stop.streams(source, "train")
        ids = chat(tok, x[0][0])
        batch = tok.pad({"input_ids": [ids]}, padding=True, return_tensors="pt").to(
            "cuda"
        )
        hidden = net(**batch, use_cache=False, output_hidden_states=True).hidden_states[
            -1
        ]
        if not torch.isfinite(hidden[:, -1]).all():
            raise ValueError(source)
        z = net.generate(**batch, max_new_tokens=2, do_sample=False)
        print(
            source, "hidden", list(hidden.shape), "decode length", z.size(1) - len(ids)
        )


@torch.inference_mode()
def check_interactive():
    net, tok = qwen().eval(), tokenizer()
    env = reflection.Bridge()
    try:
        s = env.ask(game=str(reflection.games("train")[0]))
        a, p, _ = reflection.act(net, tok, s["obs"], s["legal"], 42)
        if not 0 < p <= 1 or a not in s["legal"]:
            raise ValueError("Invalid command")
        result = env.ask(act=a)
        if not result["obs"]:
            raise ValueError("No feedback")
        print("Legal ALFWorld action and feedback verified")
        if not memory.reply(net, tok, s["obs"], 42, 10, True):
            raise ValueError("Reader empty")
        print("QA generation verified on train text")
    finally:
        env.close()


if __name__ == "__main__":
    check_text()
    gc.collect()
    torch.cuda.empty_cache()
    check_interactive()
