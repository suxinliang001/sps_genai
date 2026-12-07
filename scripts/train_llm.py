"""Reproduce Module 9 GPT-2 SFT, then perform format-reward REINFORCE."""

import argparse
import copy
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader, Dataset

from app.llm_common import (
    BASE_MODEL, DATA_DIR, ROOT, RL_DIR, SFT_DIR, base_model_for, device_for,
    leave_one_out_advantages, load_adapter, manifest, rollout,
    seed_everything, tokenizer_for, trajectory_log_probs,
)
from app.rl_format import FORMAT_DESCRIPTION, format_checks, format_passes, format_reward

REPORTS = ROOT / "assignment5" / "reports"


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def records(split: str) -> list[dict]:
    return [json.loads(line) for line in (DATA_DIR / f"{split}.jsonl").read_text().splitlines()]


def log(event: dict):
    print(json.dumps(event, ensure_ascii=False), flush=True)


def versions():
    return {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "datasets")}


def prepare(args):
    from datasets import load_dataset
    api = HfApi()
    base_revision = api.model_info(BASE_MODEL).sha
    data_revision = api.dataset_info("berkeley-nest/Nectar").sha
    stream = load_dataset(
        "berkeley-nest/Nectar", split="train", streaming=True,
        revision=data_revision,
    ).shuffle(seed=args.seed, buffer_size=256)
    selected, seen = [], set()
    for row in stream:
        prompt = row["prompt"].strip()
        key = " ".join(prompt.lower().split())
        # Keep compact single-turn examples and the top-ranked answer.
        if not row.get("good_natured", False) or row.get("turns") != 1:
            continue
        if not (35 <= len(prompt) <= 450) or key in seen:
            continue
        answer = min(row["answers"], key=lambda value: value["rank"])["answer"].strip()
        if not answer or len(answer) < 20:
            continue
        selected.append({"id": hashlib.sha256(key.encode()).hexdigest(), "prompt": prompt, "answer": answer})
        seen.add(key)
        if len(selected) == args.train_samples + args.test_samples:
            break
    if len(selected) != args.train_samples + args.test_samples:
        raise RuntimeError("Could not collect the requested number of unique examples")
    random.Random(args.seed).shuffle(selected)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits = {"train": selected[:args.train_samples], "test": selected[args.train_samples:]}
    hashes = {}
    for split, values in splits.items():
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values)
        (DATA_DIR / f"{split}.jsonl").write_text(data)
        hashes[split] = hashlib.sha256(data.encode()).hexdigest()
    info = {
        "base_model": BASE_MODEL, "base_revision": base_revision,
        "dataset": "berkeley-nest/Nectar", "dataset_revision": data_revision,
        "seed": args.seed, "train_samples": args.train_samples, "test_samples": args.test_samples,
        "selection": "Seeded stream shuffle (buffer 256), unique compact single-turn good_natured prompts; minimum-rank answer",
        "split_sha256": hashes,
    }
    save_json(DATA_DIR / "manifest.json", info)
    log(info)
    cache(args)


def cache(args):
    revision = manifest()["base_revision"]
    tokenizer_for(revision)
    model = base_model_for(revision)
    log({"cached": BASE_MODEL, "revision": revision, "parameters": model.num_parameters()})


class QADataset(Dataset):
    def __init__(self, rows, tokenizer):
        self.samples = []
        for row in rows:
            prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)[-96:]
            answer = tokenizer.encode(" " + row["answer"], add_special_tokens=False, truncation=True, max_length=95)
            answer += [tokenizer.eos_token_id]
            self.samples.append((prompt + answer, [-100] * len(prompt) + answer))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate_qa(batch, pad_id):
    size = max(len(item[0]) for item in batch)
    return {
        "input_ids": torch.tensor([x + [pad_id] * (size - len(x)) for x, y in batch]),
        "labels": torch.tensor([y + [-100] * (size - len(y)) for x, y in batch]),
        "attention_mask": torch.tensor([[1] * len(x) + [0] * (size - len(x)) for x, y in batch]),
    }


@torch.no_grad()
def test_loss(model, loader, device):
    model.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        n = int(batch["labels"][:, 1:].ne(-100).sum())
        total += float(model(**batch).loss) * n
        count += n
    return total / count


def sft(args):
    started = time.monotonic()
    seed_everything(args.seed)
    device = device_for(args.device)
    info = manifest()
    tokenizer = tokenizer_for(info["base_revision"])
    base = base_model_for(info["base_revision"])
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=["c_attn", "c_proj"], fan_in_fan_out=True,
    )).to(device)
    from functools import partial
    collate = partial(collate_qa, pad_id=tokenizer.eos_token_id)
    train_loader = DataLoader(QADataset(records("train"), tokenizer), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(QADataset(records("test"), tokenizer), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    before = test_loss(model, test_loader, device)
    log({"stage": "sft", "device": str(device), "test_loss_before": before})
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for step, batch in enumerate(train_loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite SFT loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())
            if step % 10 == 0:
                log({"stage": "sft", "epoch": epoch + 1, "batch": step + 1, "loss": float(loss.detach())})
        entry = {"epoch": epoch + 1, "train_loss": total / len(train_loader), "test_loss": test_loss(model, test_loader, device)}
        history.append(entry)
        log(entry)
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(SFT_DIR, safe_serialization=True)
    summary = {
        "stage": "module9_sft", **info, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "max_prompt_tokens": 96, "max_answer_tokens_including_eos": 96,
        "test_loss_before": before, "history": history, "device": str(device),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "versions": versions(), "elapsed_seconds": time.monotonic() - started,
    }
    save_json(SFT_DIR / "training_summary.json", summary)


def rl(args):
    started = time.monotonic()
    seed_everything(args.seed)
    device = device_for(args.device)
    model, tokenizer = load_adapter(SFT_DIR, device, trainable=True)
    model.eval()
    reference = copy.deepcopy(model).eval()
    reference.requires_grad_(False)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    rows = records("train")
    rng = random.Random(args.seed)
    history = []
    for step in range(args.steps):
        prompts = [row["prompt"] for row in rng.sample(rows, args.prompts_per_batch) for _ in range(args.group_size)]
        encoded, sequences, responses, mask, texts = rollout(model, tokenizer, prompts, device, args.max_new_tokens)
        with torch.no_grad():
            reference_logp = trajectory_log_probs(reference, encoded, sequences, responses, mask)
        optimizer.zero_grad(set_to_none=True)
        logp = trajectory_log_probs(model, encoded, sequences, responses, mask)
        rewards = torch.tensor([format_reward(text) for text in texts], device=device)
        # REINFORCE for E[R] - beta KL(policy || frozen SFT reference).
        # Detaching the sampled KL cost gives the score-function gradient;
        # the extra score term in d KL has zero expectation.
        sampled_log_ratio = logp.detach() - reference_logp
        returns = rewards - args.kl_beta * sampled_log_ratio
        advantages = leave_one_out_advantages(returns, args.group_size).detach()
        loss = -(advantages * logp).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite policy loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        entry = {
            "step": step + 1, "mean_reward": float(rewards.mean()),
            "format_pass_rate": sum(format_passes(text) for text in texts) / len(texts),
            "mean_sampled_log_ratio": float(sampled_log_ratio.mean()),
            "loss": float(loss.detach()), "gradient_norm": float(grad_norm),
        }
        history.append(entry)
        if step % 5 == 0 or step == args.steps - 1:
            log({"stage": "rl", **entry, "example": texts[0]})
            save_json(REPORTS / "rl_training_history.json", history)
        if (step + 1) % 25 == 0 or step == args.steps - 1:
            RL_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(RL_DIR, safe_serialization=True)
            save_json(RL_DIR / "training_summary.json", {
                "stage": "assignment5_rl", **manifest(), "algorithm": "REINFORCE with leave-one-out baseline",
                "initial_adapter": "models/llm_sft", "reference_policy": "frozen copy of initial SFT model",
                "format": FORMAT_DESCRIPTION, "steps_completed": step + 1,
                "group_size": args.group_size, "prompts_per_batch": args.prompts_per_batch,
                "max_new_tokens": args.max_new_tokens, "temperature": 1.0, "top_k": 0, "top_p": 1.0,
                "learning_rate": args.learning_rate, "kl_beta": args.kl_beta, "seed": args.seed,
                "device": str(device), "versions": versions(), "elapsed_seconds": time.monotonic() - started,
                "history": history,
            })


def evaluate(args):
    device = device_for(args.device)
    results = {}
    rows = records("test")[:args.eval_samples]
    for label, path in (("sft", SFT_DIR), ("rl", RL_DIR)):
        model, tokenizer = load_adapter(path, device)
        examples = []
        for index, row in enumerate(rows):
            seed_everything(args.seed + index)
            _, _, _, _, texts = rollout(model, tokenizer, [row["prompt"]], device, args.max_new_tokens)
            text = texts[0]
            examples.append({"id": row["id"], "prompt": row["prompt"], "seed": args.seed + index,
                             "response": text, "reward": format_reward(text), "checks": format_checks(text), "passes": format_passes(text)})
            if index % 8 == 0:
                log({"stage": "evaluation", "model": label, "completed": index + 1})
        results[label] = {
            "samples": len(examples), "mean_reward": sum(e["reward"] for e in examples) / len(examples),
            "format_pass_rate": sum(e["passes"] for e in examples) / len(examples),
            "examples": examples,
        }
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
    report = {
        "format": FORMAT_DESCRIPTION, "generation": {"max_new_tokens": args.max_new_tokens, "temperature": 1.0, "top_k": 0, "top_p": 1.0},
        "evaluation_seed": args.seed, "held_out": True, "same_prompts_and_seeds": True,
        "checkpoint_selection": "Final training step; held-out prompts were not used for selection",
        "measures": "Formatting only; not a measure of factual correctness or answer quality",
        "results": results,
    }
    save_json(REPORTS / "evaluation.json", report)
    log({label: {key: value for key, value in result.items() if key != "examples"} for label, result in results.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "cache", "sft", "rl", "evaluate"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=256)
    parser.add_argument("--test-samples", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--prompts-per-batch", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--kl-beta", type=float, default=0.01)
    parser.add_argument("--eval-samples", type=int, default=32)
    args = parser.parse_args()
    if min(args.threads, args.train_samples, args.test_samples, args.epochs, args.batch_size,
           args.steps, args.prompts_per_batch, args.max_new_tokens, args.eval_samples) < 1:
        parser.error("Counts and lengths must be positive")
    if args.group_size < 2 or args.max_new_tokens > 128 or args.learning_rate <= 0 or args.kl_beta < 0:
        parser.error("Need group-size >= 2, 1-128 output tokens, positive learning rate, and nonnegative KL beta")
    torch.set_num_threads(args.threads)
    REPORTS.mkdir(parents=True, exist_ok=True)
    globals()[args.stage](args)


if __name__ == "__main__":
    main()
