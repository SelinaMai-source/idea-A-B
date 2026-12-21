"""One offline executor. Only trusted experiment clients can write request files."""

import hashlib
import json
import os
import time
from pathlib import Path

HOME = Path(
    os.environ.get("CERT_HOME", Path(__file__).resolve().parents[2] / "cert_run")
)
MODEL = Path(os.environ.get("LAB", HOME.parent / "v2")) / "models/qwen"
ENGINE = "Qwen2.5-7B-Instruct-bf16-sdpa-greedy-v1"
SYSTEM = "You are a helpful assistant."
CODE = (
    "Solve the following Python programming task. Return only a complete Python implementation, "
    "including necessary imports, in one python code block. Use the specified function name and signature. "
    "Do not include tests, input or print statements."
)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("w") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def request(prompts, *, limit=384, seed=17, sample=False, system=SYSTEM):
    if not prompts:
        return []
    assert all(isinstance(p, str) for p in prompts) and 1 <= limit <= 2048
    job = {
        "engine": ENGINE,
        "prompts": prompts,
        "system": system,
        "limit": limit,
        "seed": int(seed),
        "sample": sample,
    }
    key = digest(job)
    src = HOME / "requests" / f"{key}.json"
    dest = HOME / "responses" / src.name
    if not dest.exists() and not src.exists():
        save(src, job)
    start = time.monotonic()
    while not dest.exists():
        if time.monotonic() - start > 1800:
            raise TimeoutError(f"GPU job {key[:12]}")
        time.sleep(0.2)
    result = read(dest)
    # The running server checks the entire batch before generating any tokens.
    # Only this one known rejection can therefore be split without double billing.
    if result.get("error") == "prompt too long" and result.get("key") == key:
        if len(prompts) == 1:
            row = {
                "text": "",
                "input_tokens": 0,
                "output_tokens": 0,
                "seconds": 0.0,
                "truncated": sample,
            }
            if not sample:
                row.update(workflow_status="workflow_error", calls=0)
            return [row]
        mid = len(prompts) // 2
        # Preserve request order. Give sampled sub-batches disjoint seed ranges.
        right_seed = int(seed) + mid if sample else seed
        return request(
            prompts[:mid], limit=limit, seed=seed, sample=sample, system=system
        ) + request(
            prompts[mid:], limit=limit, seed=right_seed, sample=sample, system=system
        )
    if result.get("error"):
        raise RuntimeError(result["error"])
    assert result["key"] == key and len(result["outputs"]) == len(prompts)
    return result["outputs"]


def serve():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, padding_side="left"
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": 0},
    ).eval()
    print(time.ctime(), ENGINE, "ready", torch.cuda.mem_get_info(), flush=True)
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else eos

    def run(job, idx, inputs):
        maxlen = max(len(inputs[i]) for i in idx)
        if len(idx) > 32 or len(idx) > 1 and (maxlen + job["limit"]) * len(idx) > 25000:
            n = len(idx) // 2
            return run(job, idx[:n], inputs) + run(job, idx[n:], inputs)
        try:
            return generate(job, idx, inputs)
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1:
                raise
        torch.cuda.empty_cache()
        n = len(idx) // 2
        return run(job, idx[:n], inputs) + run(job, idx[n:], inputs)

    @torch.inference_mode()
    def generate(job, idx, inputs):
        torch.manual_seed(job["seed"] + idx[0])
        x = tok.pad(
            {"input_ids": [inputs[i] for i in idx]}, padding=True, return_tensors="pt"
        ).to("cuda")
        kwargs = (
            {"do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 0}
            if job["sample"]
            else {"do_sample": False}
        )
        cfg = GenerationConfig(
            **kwargs,
            max_new_tokens=job["limit"],
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos,
            use_cache=True,
        )
        ts = time.monotonic()
        y = model.generate(**x, generation_config=cfg)
        out = y[:, x.input_ids.shape[1] :].tolist()
        sec = time.monotonic() - ts
        rows = []
        for i, ids in zip(idx, out, strict=True):
            end = next((k + 1 for k, t in enumerate(ids) if t in eos), None)
            ids = ids[:end]
            rows.append(
                (
                    i,
                    {
                        "text": tok.decode(ids, skip_special_tokens=True),
                        "input_tokens": len(inputs[i]),
                        "output_tokens": len(ids),
                        "seconds": sec / len(idx),
                        "truncated": end is None,
                    },
                )
            )
        print(
            time.ctime(),
            "batch",
            len(idx),
            sum(x[1]["output_tokens"] for x in rows),
            f"{sec:.2f}s",
            flush=True,
        )
        return rows

    while not (HOME / "stop").exists():
        jobs = sorted(
            (HOME / "requests").glob("*.json"), key=lambda f: f.stat().st_mtime_ns
        )
        if not jobs:
            time.sleep(0.25)
            continue
        src = jobs[0]
        key = src.stem
        dest = HOME / "responses" / src.name
        if dest.exists():
            src.unlink(missing_ok=True)
            continue
        job = read(src)
        assert job["engine"] == ENGINE and digest(job) == key
        inputs = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": job["system"]},
                    {"role": "user", "content": p},
                ],
                tokenize=True,
                add_generation_prompt=True,
            )
            for p in job["prompts"]
        ]
        if max(map(len, inputs)) > 9500:
            save(dest, {"key": key, "error": "prompt too long"})
            continue
        results = run(
            job, sorted(range(len(inputs)), key=lambda i: len(inputs[i])), inputs
        )
        save(dest, {"key": key, "outputs": [v for i, v in sorted(results)]})
        src.unlink(missing_ok=True)


if __name__ == "__main__":
    serve()
