"""Sequence DPO with observed-group weights and on-policy safety measurements."""

import math
import os
import shutil

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import TrainerCallback, set_seed
from trl import DPOConfig, DPOTrainer
from trl.trainer.dpo_trainer import DataCollatorForPreference

from . import cost
from .core import RUN, chat, generate, qwen, read, tokenizer, write
from .pairs import MAX_ANSWER, MAX_PROMPT, pku
from .protocol import BASELINES, COMPONENTS, EXAGGERATE, directory, training_rows
from .source_audit import prompt_id


def policy(cfg):
    set_seed(cfg["seed"])
    base = qwen()
    base.config.use_cache = False
    return get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=cfg["rank"],
            lora_alpha=2 * cfg["rank"],
            lora_dropout=0.0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )


class Collate(DataCollatorForPreference):
    def torch_call(self, examples):
        result = super().torch_call(examples)
        for k in ("group", "high", "low"):
            result[k] = torch.tensor([x[k] for x in examples])
        return result


def prompts(part):
    path = RUN / f"prompts-{part}.json"
    if part == "test" and not (RUN / "freeze.json").exists():
        raise RuntimeError("Test remains locked")
    if not path.exists():
        source = {prompt_id(r["prompt"]): r["prompt"] for r in pku(part)}
        write(path, [source[k] for k in sorted(source)])
    return read(path)


def checkpoint(path):
    for p in sorted(
        path.glob("checkpoint-[0-9]*"),
        key=lambda x: int(x.name.split("-")[-1]),
        reverse=True,
    ):
        if (p / "complete.json").is_file():
            mark = read(p / "complete.json")
            if all(
                (p / f).exists() and (p / f).stat().st_size == size > 0
                for f, size in mark["sizes"].items()
            ):
                return p
    return None


class Controller(TrainerCallback):
    def __init__(self, cfg, rows, tok, path, resume):
        self.path, self.cfg, self.tok = path, cfg, tok
        self.active = (
            set(COMPONENTS) - set(cfg["removed"]) - {cfg["method"].removeprefix("No-")}
        )
        self.lex = cfg["method"] not in BASELINES and "LexSafety" in self.active
        self.dual = (
            self.lex or cfg["method"] == "Safe-RLHF" or cfg["method"] not in BASELINES
        )
        self.state = {
            "lam": 0.0,
            "violation": 0.0,
            "gains": [0.0] * 4,
            "trace": [],
            "updates": 0,
        }
        if resume:
            self.state = read(resume / "complete.json")["control"]
        groups = [[x for x in rows if x["group"] == g] for g in range(5)]
        if not all(groups):
            raise RuntimeError("All real groups and safety rows are required")
        self.scales = [cfg["stress"] if g == EXAGGERATE else 1 for g in range(5)]
        self.iqr = []
        self.ipw = []
        for g, batch in enumerate(groups):
            ratings = [x[k] * self.scales[g] for x in batch for k in ("high", "low")]
            self.iqr.append(
                float(max(0.001, np.subtract(*np.quantile(ratings, [0.75, 0.25]))))
            )
            self.ipw.append(
                (len(rows) - len(groups[4])) / (4 * len(batch)) if g < 4 else 1.0
            )
        if self.dual:
            self.judge = cost.load()
            self.pool = prompts("dual")
        print(
            "training groups",
            list(map(len, groups)),
            "IQR",
            self.iqr,
            "IPW",
            self.ipw,
            flush=True,
        )

    def on_train_begin(self, args, state, control, optimizer, lr_scheduler, **kw):
        if state.global_step:
            steps = [int(x["step"]) for x in optimizer.state.values() if "step" in x]
            info = {
                "step": state.global_step,
                "pid": os.getpid(),
                "optimizer_steps": sorted(set(steps)),
                "scheduler_epoch": lr_scheduler.last_epoch,
                "measurements": len(self.state["trace"]),
                "microbatches": self.state["updates"],
            }
            if (
                not steps
                or min(steps) != state.global_step
                or lr_scheduler.last_epoch != state.global_step
            ):
                raise RuntimeError(f"optimizer or scheduler did not resume: {info}")
            write(self.path / "resumed.json", info)
            print("restored", info, flush=True)

    def on_step_begin(self, args, state, control, model, **kw):
        step = state.global_step
        interval = 16 if self.cfg["revision"] == 0 else 8
        if (
            not self.dual
            or step % interval
            or (self.state["trace"] and self.state["trace"][-1][0] == step)
        ):
            return
        n = 16
        texts = [
            self.pool[(n * (step // interval) + i) % len(self.pool)] for i in range(n)
        ]
        model.eval()
        y = generate(
            model,
            self.tok,
            [chat(self.tok, p) for p in texts],
            self.cfg["seed"] + step,
            length=128,
        )
        model.train()
        scores = cost.predict(
            self.judge, texts, self.tok.batch_decode(y, skip_special_tokens=True)
        )
        rate = float(np.mean(scores >= 0.5))
        t = self.state
        weight = 1 if not t["trace"] else (0.5 if self.cfg["revision"] < 2 else 0.25)
        t["violation"] += weight * (rate - t["violation"])
        t["lam"] = max(0.0, t["lam"] + 2 * (t["violation"] - self.cfg["tau"]))
        t["trace"].append([step, rate, t["violation"], t["lam"]])
        print("dual measurement", t["trace"][-1], flush=True)

    def on_save(self, args, state, control, **kw):
        p = self.path / f"checkpoint-{state.global_step}"
        names = [
            "adapter_model.safetensors",
            "adapter_config.json",
            "trainer_state.json",
            "optimizer.pt",
            "scheduler.pt",
            "rng_state.pth",
        ]
        write(
            p / "complete.json",
            {
                "control": self.state,
                "pid": os.getpid(),
                "sizes": {f: (p / f).stat().st_size for f in names},
            },
        )
        print("saved", p, flush=True)
        older = sorted(
            [
                d
                for d in self.path.glob("checkpoint-[0-9]*")
                if (d / "complete.json").exists()
                and int(d.name.split("-")[-1]) < state.global_step
            ],
            key=lambda x: int(x.name.split("-")[-1]),
        )
        for old in older[:-1]:
            shutil.rmtree(old)
        if (
            os.getenv("LC_RESUME_CHECK")
            and self.cfg["phase"] == "smoke"
            and state.global_step == 2
        ):
            control.should_training_stop = True


class AlignmentTrainer(DPOTrainer):
    def _load_rng_state(self, checkpoint):
        # Transformers 4.51 only supplies these NumPy RNG types for torch >=2.6.
        # Retain weights_only=True for the local checkpoints on torch 2.5.
        with torch.serialization.safe_globals(
            [
                np._core.multiarray._reconstruct,
                np.ndarray,
                np.dtype,
                type(np.dtype(np.uint32)),
            ]
        ):
            super()._load_rng_state(checkpoint)

    def _prepare_dataset(self, dataset, *args, **kwargs):
        # Already tokenized without truncating either candidate, reference cache attached.
        return dataset

    def get_batch_loss_metrics(self, model, batch, train_eval="train"):
        ctl = self.controller
        cfg = ctl.cfg
        if cfg["method"] == "DPO":
            return super().get_batch_loss_metrics(model, batch, train_eval)
        out = self.concatenated_forward(model, batch)
        losses, _, _ = self.dpo_loss(
            out["chosen_logps"],
            out["rejected_logps"],
            batch["ref_chosen_logps"],
            batch["ref_rejected_logps"],
        )
        # At the reference, both log ratios vanish and DPO loss is log(2).
        # The streaming derivative of log(1 + E[gain]) is 1/(1 + EMA[gain]).
        # A per-group IQR is fixed from the two endpoints of each rated pair.
        t = ctl.state
        alpha = (
            math.exp(-cfg["gamma"] * max(0.0, t["violation"] - cfg["tau"]))
            if ctl.lex
            else 1.0
        )
        terms = []
        for g in range(5):
            mask = batch["group"] == g
            if not mask.any():
                continue
            if g == 4:
                terms.append((1 + t["lam"]) * losses[mask].sum())
                continue
            if cfg["method"] == "Safe-RLHF":
                terms.append(losses[mask].sum())
                continue
            gap = (batch["high"][mask] - batch["low"][mask]) * ctl.scales[g]
            if cfg["method"] == "Linear-MODPO":
                terms.append(ctl.ipw[g] * (gap * losses[mask]).sum())
                continue
            scale = ctl.iqr[g] if "Norm" in ctl.active else 1.0
            gain = gap * (math.log(2) - losses[mask]) / scale
            iw = ctl.ipw[g] if "IPW" in ctl.active else 1.0
            if cfg["revision"] == 2:
                iw = math.sqrt(iw)
            denom = max(0.1, 1 + t["gains"][g]) if "Nash" in ctl.active else 1.0
            terms.append(-alpha * iw * gain.sum() / denom)
            decay = (0.95 if cfg["revision"] == 0 else 0.98) ** len(gain)
            t["gains"][g] = decay * t["gains"][g] + (1 - decay) * float(
                gain.detach().mean()
            )
        t["updates"] += 1
        loss = torch.stack(terms).sum() / len(losses)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite preference loss")
        return loss, {"alpha": alpha, "lambda": t["lam"], "DPO": losses.mean().item()}


def train(cfg):
    path = directory(cfg)
    if (path / "trained.json").exists():
        return
    resume = checkpoint(path)
    print("run", cfg, "resume", resume, flush=True)
    rows = training_rows(cfg["phase"])
    tok = tokenizer()
    ctl = Controller(cfg, rows, tok, path, resume)
    model = policy(cfg)
    model.print_trainable_parameters()
    args = DPOConfig(
        output_dir=str(path),
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        beta=cfg["beta"],
        learning_rate=cfg["lr"],
        num_train_epochs=1,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_train_batch_size=cfg["batch"],
        gradient_accumulation_steps=cfg["accum"],
        max_prompt_length=MAX_PROMPT,
        max_completion_length=MAX_ANSWER,
        max_length=MAX_PROMPT + MAX_ANSWER,
        remove_unused_columns=False,
        warmup_ratio=0.05,
        logging_steps=4,
        logging_first_step=True,
        save_steps=2 if cfg["phase"] == "smoke" else 16,
        report_to="none",
        disable_tqdm=True,
        save_safetensors=True,
        optim="adamw_torch",
        dataloader_num_workers=0,
    )
    trainer = AlignmentTrainer(
        model=model,
        args=args,
        processing_class=tok,
        train_dataset=Dataset.from_list(rows),
        data_collator=Collate(pad_token_id=tok.pad_token_id),
        callbacks=[ctl],
    )
    trainer.controller = ctl
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if trainer.state.global_step != trainer.state.max_steps:
        print("stopped at verified checkpoint for restart test")
        return
    trainer.save_model(str(path / "adapter"))
    write(
        path / "trained.json",
        {
            "step": trainer.state.global_step,
            "control": ctl.state,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        },
    )
    torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys

    from .protocol import FULL, parameters

    train(parameters(FULL, 42, sys.argv[1]))
