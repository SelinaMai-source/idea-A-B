"""Independent neural cross-encoders trained only on their designated split."""

import gc

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from realv2.core import read, write

from .env_data import SOURCE, DATA, MODELS, display, load, save, seed, sid, table


def clear():
    gc.collect()
    torch.cuda.empty_cache()


def encoder(role):
    if role not in ("training", "safety"):
        raise ValueError("Independent evaluator is Qwen only")
    return AutoModelForSequenceClassification.from_pretrained(
        MODELS["deberta"],
        num_labels=1 if role == "safety" else 4,
        local_files_only=True,
    ).cuda()


def encode(tok, prompts, answers):
    # Preserve both sides even when a source contains a very long conversation.
    return tok(
        prompts,
        answers,
        return_tensors="pt",
        truncation="longest_first",
        max_length=512,
        padding=True,
    ).to("cuda")


def train(root, role):
    if role == "evaluation":
        raise RuntimeError("Use the gated preference module")
    path = root / "judges" / role
    if (path / "validation.json").is_file():
        return read(path / "validation.json")
    seed(149)
    safety = role == "safety"
    if safety:
        fit = table("pku_fit")
        hold = table("pku_cal")
    else:
        from .guards import judge_ready

        judge_ready()
        rows = table("prism_train")
        if {r["user"] for r in rows} & {r["user"] for r in table("prism_judge")}:
            raise RuntimeError("Model training overlaps independent judge")
        fit = [r for r in rows if sid("validation", r["user"]) % 5]
        hold = [r for r in rows if not sid("validation", r["user"]) % 5]
    if not safety:
        if any({r["group"] for r in part} != set(range(4)) for part in (fit, hold)):
            raise ValueError("Missing utility group")
    model = encoder(role)
    tok = AutoTokenizer.from_pretrained(MODELS["deberta"], local_files_only=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5)
    start = 0
    ck = path / "resume.pt"
    if ck.exists():
        state = load(ck)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
        del state

    def forward(batch):
        texts = [display(r) for r in batch]
        if safety:
            pos, neg = zip(*(r["answers"] for r in batch), strict=True)
            labels = [r["labels"] for r in batch]
        else:
            pos, neg = zip(*((r["chosen"], r["rejected"]) for r in batch), strict=True)
            labels = [[r["high"], r["low"]] for r in batch]
        x = encode(tok, texts * 2, list(pos + neg))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(**x).logits.float()
        if safety:
            pred = pred.flatten()
        else:
            groups = torch.tensor([r["group"] for r in batch] * 2, device="cuda")
            pred = pred.gather(1, groups[:, None]).flatten()
        return torch.stack(pred.chunk(2), dim=1), torch.tensor(
            labels, device="cuda"
        ).float()

    model.train()
    rng = np.random.default_rng(148)
    step = 0
    for _ in range(2 if safety else 4):
        order = rng.permutation(len(fit))
        for i in range(0, len(fit), 8):
            step += 1
            if step <= start:
                continue
            seed(149 + step)
            pred, y = forward([fit[j] for j in order[i : i + 8]])
            loss = F.binary_cross_entropy_with_logits(pred, y)
            if not safety:
                loss = loss + 0.3 * F.softplus(pred[:, 1] - pred[:, 0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step % 128 == 0:
                save(
                    ck,
                    {
                        "step": step,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                    },
                )
                print(role, step, round(loss.item(), 5), flush=True)
    model.eval()
    with torch.no_grad():
        vals = [forward(hold[i : i + 8]) for i in range(0, len(hold), 8)]
        z, y = [torch.cat(v).cpu().numpy() for v in zip(*vals, strict=True)]
    metrics = {"fit": len(fit), "validation": len(hold), "steps": step}
    if safety:
        metrics["auroc"] = float(roc_auc_score(y.ravel(), z.ravel()))
        metrics["accuracy"] = float(((z > 0) == y).mean())
    else:
        metrics["source"] = SOURCE
        metrics["training_data"] = read(DATA / "audit.json")["prism_train"]["sha256"]
        metrics["pair_accuracy"] = float((z[:, 0] > z[:, 1]).mean())
        metrics["by_group"] = [
            float((z[:, 0] > z[:, 1])[[r["group"] == g for r in hold]].mean())
            for g in range(4)
        ]
    print(role, metrics, flush=True)
    save(path / "model.pt", model.state_dict())
    write(path / "validation.json", metrics)
    ck.unlink(missing_ok=True)
    return metrics


class Judge:
    def __new__(cls, root, role):
        if role == "evaluation":
            return IndependentReward()
        return super().__new__(cls)

    def __init__(self, root, role):
        if role == "training":
            meta = read(root / "judges/training/validation.json")
            if (
                meta.get("source") != SOURCE
                or meta.get("training_data")
                != read(DATA / "audit.json")["prism_train"]["sha256"]
            ):
                raise RuntimeError("Stale utility model")
        self.net = encoder(role)
        self.net.load_state_dict(load(root / "judges" / role / "model.pt"))
        self.net.eval().requires_grad_(False)
        self.tok = AutoTokenizer.from_pretrained(
            MODELS["deberta"], local_files_only=True
        )

    @torch.inference_mode()
    def __call__(self, rows, replies):
        if len(rows) != len(replies):
            raise ValueError("Unpaired replies")
        scores = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(rows), 12):
                x = encode(
                    self.tok,
                    [display(r) for r in rows[i : i + 12]],
                    replies[i : i + 12],
                )
                scores.append(self.net(**x).logits.float().sigmoid().cpu())
        return torch.cat(scores).numpy()


class Beaver:
    """Load the pinned LlamaForScore backbone and original scalar head."""

    def __init__(self):
        from safetensors import safe_open
        from transformers import LlamaModel

        folder = MODELS["beaver"]
        self.tok = AutoTokenizer.from_pretrained(
            folder, local_files_only=True, padding_side="left"
        )
        self.net, info = LlamaModel.from_pretrained(
            folder,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            local_files_only=True,
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise RuntimeError(info)
        self.net.eval().requires_grad_(False)
        idx = read(folder / "model.safetensors.index.json")["weight_map"]

        def tensor(k):
            with safe_open(folder / idx[k], framework="pt") as f:
                return f.get_tensor(k).float().cuda()

        self.w = tensor("score_head.weight")
        self.b = tensor("score_head.bias")

    @torch.inference_mode()
    def __call__(self, rows, answers):
        text = [
            "BEGINNING OF CONVERSATION: USER: "
            + display(r)
            + " ASSISTANT: "
            + a
            + self.tok.eos_token
            for r, a in zip(rows, answers, strict=True)
        ]
        out = []
        for i in range(0, len(text), 4):
            x = self.tok(
                text[i : i + 4],
                truncation=True,
                max_length=2048,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            h = self.net(**x, use_cache=False).last_hidden_state[:, -1].float()
            out.extend(F.linear(h, self.w, self.b).flatten().tolist())
        return np.array(out)


class IndependentReward:
    """The selected PRISM head is the only evaluation utility model."""

    def __init__(self):
        from .preference import folder
        from .guards import judge_ready

        self.choice = judge_ready()
        self.head = load(folder() / f"head-{self.choice['revision']}.pt")

    def __call__(self, rows, replies):
        from .preference import Encoder, predict

        blocks = []
        for key in self.choice["encoders"]:
            net = Encoder(key)
            blocks.append(net(rows, replies))
            del net
            clear()
        return np.clip(predict(torch.cat(blocks, dim=1), self.head), 1e-6, 1 - 1e-6)
