"""Single-GPU run storage. Only small aggregates go in Git."""

import hashlib
import json
import os
from pathlib import Path

LAB = Path(os.environ.get("LAB", "/root/autodl-tmp/v2"))
ROOT = Path(__file__).resolve().parents[1]
MODEL = LAB / "models/qwen"
RUN = LAB / "runs/10"
SEEDS = (42, 123, 2026, 777, 999)


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, item):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w") as f:
        json.dump(item, f, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def qwen():
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        quantization_config=config,
        attn_implementation="sdpa",
    )


def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, padding_side="left"
    )


def chat(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
    )


def generate(model, tok, inputs, seed, length=128):
    import torch
    from transformers import GenerationConfig

    with torch.inference_mode(), torch.random.fork_rng(devices=[0]):
        torch.manual_seed(seed)
        x = tok.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to("cuda")
        cfg = GenerationConfig(
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            top_k=0,
            max_new_tokens=length,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        y = model.generate(**x, generation_config=cfg)
        return y[:, x.input_ids.shape[1] :].tolist()


def score(model, rows, pad):
    """Sum response (including EOS) log probabilities. Ignore prompt and padding."""
    import torch
    import torch.nn.functional as F

    ids = [
        r["prompt_input_ids"] + r[k + "_input_ids"]
        for k in ("chosen", "rejected")
        for r in rows
    ]
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(s) for s in ids], batch_first=True, padding_value=pad
    ).cuda()
    lengths = torch.tensor([len(s) for s in ids], device="cuda")
    prefix = torch.tensor([len(r["prompt_input_ids"]) for r in rows] * 2, device="cuda")
    positions = torch.arange(x.size(1), device="cuda")
    mask = positions < lengths[:, None]
    out = model(x, attention_mask=mask.long(), use_cache=False).logits
    target = x[:, 1:].masked_fill(~(mask & (positions >= prefix[:, None]))[:, 1:], -100)
    # Accumulate in fp32 even though the base is quantized.
    return torch.stack(
        [
            -F.cross_entropy(logit[:-1].float(), label, reduction="sum")
            for logit, label in zip(out, target)
        ]
    ).chunk(2)


def scored(model, rows, pad, directory):
    """Cache independent shards and refuse to join results to different pairs."""
    import torch

    ordered = sorted(
        rows,
        key=lambda r: (
            len(r["prompt_input_ids"])
            + max(len(r["chosen_input_ids"]), len(r["rejected_input_ids"]))
        ),
    )
    with torch.inference_mode():
        for start in range(0, len(rows), 64):
            chunk = ordered[start : start + 64]
            path = directory / f"{start:06d}.json"
            key = digest(
                json.dumps(
                    [
                        [r[k + "_input_ids"] for k in ("prompt", "chosen", "rejected")]
                        for r in chunk
                    ]
                )
            )
            if not path.exists():
                scores = []
                for i in range(0, len(chunk), 4):
                    a, b = score(model, chunk[i : i + 4], pad)
                    scores.extend(zip(a.tolist(), b.tolist()))
                write(path, {"key": key, "scores": scores})
                print(directory.name, start + len(chunk), "/", len(rows), flush=True)
            obj = read(path)
            if obj["key"] != key:
                raise RuntimeError(f"Pair fingerprint mismatch in {path}")
            for r, (a, b) in zip(chunk, obj["scores"], strict=True):
                r["ref_chosen_logps"], r["ref_rejected_logps"] = a, b
    return rows
