"""Shared GPT-2, adapter, prompt, and trajectory helpers."""

import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "openai-community/gpt2"
DATA_DIR = ROOT / "assignment5" / "data"
SFT_DIR = ROOT / "models" / "llm_sft"
RL_DIR = ROOT / "models" / "llm_rl"
BASE_DIR = ROOT / "models" / "base_gpt2"


def model_source(revision: str):
    """Prefer the complete base weights included in the distribution package."""
    if BASE_DIR.exists():
        source = json.loads((BASE_DIR / "source.json").read_text())
        if source.get("revision") != revision:
            raise ValueError("Packaged GPT-2 base revision does not match the adapter")
        return str(BASE_DIR), {}
    return BASE_MODEL, {"revision": revision}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def device_for(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def manifest() -> dict:
    return json.loads((DATA_DIR / "manifest.json").read_text())


def tokenizer_for(revision: str, local_only: bool = False):
    source, options = model_source(revision)
    tokenizer = AutoTokenizer.from_pretrained(source, **options, local_files_only=local_only)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def base_model_for(revision: str, local_only: bool = False):
    source, options = model_source(revision)
    model = AutoModelForCausalLM.from_pretrained(
        source, **options, local_files_only=local_only,
        attn_implementation="eager", use_safetensors=True,
    )
    model.config.pad_token_id = model.config.eos_token_id
    return model


def load_adapter(path: Path, device: torch.device, trainable: bool = False):
    metadata = json.loads((path / "training_summary.json").read_text())
    model = PeftModel.from_pretrained(
        base_model_for(metadata["base_revision"]), str(path), is_trainable=trainable,
    ).to(device)
    return model, tokenizer_for(metadata["base_revision"])


def make_prompt(question: str) -> str:
    text = question.strip()
    if text.startswith("Human:") and text.endswith("Assistant:"):
        return text
    return f"Human: {text}\n\nAssistant:"


def encode_prompts(tokenizer, prompts: list[str], device: torch.device):
    old_side = tokenizer.truncation_side
    tokenizer.truncation_side = "left"
    try:
        encoded = tokenizer(prompts, padding=True, truncation=True, max_length=96, return_tensors="pt")
    finally:
        tokenizer.truncation_side = old_side
    return {key: value.to(device) for key, value in encoded.items()}


def completion_mask(tokens: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Include the first EOS action, but exclude all padding/actions after it."""
    is_eos = tokens.eq(eos_id)
    prior_eos = is_eos.long().cumsum(dim=1) - is_eos.long()
    return prior_eos.eq(0)


@torch.no_grad()
def rollout(model, tokenizer, prompts: list[str], device, max_new_tokens: int):
    model.eval()  # Disable dropout; replay must use the very same policy.
    encoded = encode_prompts(tokenizer, prompts, device)
    sequences = model.generate(
        **encoded, max_new_tokens=max_new_tokens, do_sample=True,
        temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    responses = sequences[:, encoded["input_ids"].shape[1]:]
    mask = completion_mask(responses, tokenizer.eos_token_id)
    texts = tokenizer.batch_decode(responses, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return encoded, sequences, responses, mask, texts


def trajectory_log_probs(model, encoded, sequences, responses, mask):
    """Teacher-force only sampled completion actions, including their EOS."""
    attention_mask = torch.cat((encoded["attention_mask"], mask.long()), dim=1)
    positions = attention_mask.long().cumsum(-1) - 1
    positions.masked_fill_(attention_mask.eq(0), 1)
    logits = model(
        input_ids=sequences, attention_mask=attention_mask,
        position_ids=positions, use_cache=False,
    ).logits
    start = encoded["input_ids"].shape[1] - 1
    action_logits = logits[:, start:start + responses.shape[1], :]
    log_probs = action_logits.log_softmax(-1).gather(-1, responses.unsqueeze(-1)).squeeze(-1)
    return (log_probs * mask).sum(dim=1)


def leave_one_out_advantages(returns: torch.Tensor, group_size: int) -> torch.Tensor:
    if group_size < 2 or returns.numel() % group_size:
        raise ValueError("Need complete groups with at least two rollouts per prompt")
    grouped = returns.reshape(-1, group_size)
    baseline = (grouped.sum(1, keepdim=True) - grouped) / (group_size - 1)
    return (grouped - baseline).reshape(-1)
