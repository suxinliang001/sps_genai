"""Raw model inference for the Module 9 and Assignment 5 checkpoints."""

import json
import os
import threading

import torch
from fastapi import APIRouter, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field

from app.llm_common import (
    BASE_MODEL, RL_DIR, SFT_DIR, base_model_for, device_for,
    encode_prompts, make_prompt, seed_everything, tokenizer_for,
)
from app.rl_format import FORMAT_DESCRIPTION, format_checks, format_reward

router = APIRouter(tags=["LLM generation"])
_LOCK = threading.Lock()
_ENGINE = None


class LLMGenerationRequest(BaseModel):
    start_word: str = Field(min_length=1, max_length=2000)
    length: int = Field(default=32, ge=1, le=128, description="Maximum NEW tokens")
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    do_sample: bool = True
    temperature: float = Field(default=1.0, ge=0.1, le=2.0)


def engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    if any(not (path / "adapter_model.safetensors").is_file() for path in (SFT_DIR, RL_DIR)):
        raise HTTPException(503, "LLM checkpoints missing. Run the SFT and RL training commands in assignment5/README.md.")
    metadata = json.loads((SFT_DIR / "training_summary.json").read_text())
    rl_metadata = json.loads((RL_DIR / "training_summary.json").read_text())
    if metadata["base_revision"] != rl_metadata["base_revision"]:
        raise HTTPException(503, "SFT and RL checkpoints use different base revisions.")
    revision = metadata["base_revision"]
    local_only = os.environ.get("LLM_LOCAL_FILES_ONLY", "0") == "1"
    device = device_for(os.environ.get("LLM_DEVICE", "cpu"))
    torch.set_num_threads(int(os.environ.get("LLM_THREADS", "4")))
    try:
        tokenizer = tokenizer_for(revision, local_only=local_only)
        model = PeftModel.from_pretrained(
            base_model_for(revision, local_only=local_only), str(SFT_DIR), adapter_name="sft",
        )
        model.load_adapter(str(RL_DIR), adapter_name="rl")
        model.to(device).eval()
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(503, "Unable to load the pinned GPT-2 base and adapters; check the server log and model cache.") from exc
    _ENGINE = model, tokenizer, device
    return _ENGINE


def generate(request: LLMGenerationRequest, adapter: str):
    if not request.start_word.strip():
        raise HTTPException(422, "start_word must contain non-whitespace text")
    # Adapter switching and RNG use are serialized, so concurrent requests cannot
    # silently select each other's checkpoint or change each other's seed.
    with _LOCK:
        model, tokenizer, device = engine()
        model.set_adapter(adapter)
        model.eval()
        seed_everything(request.seed)
        encoded = encode_prompts(tokenizer, [make_prompt(request.start_word)], device)
        options = {"do_sample": request.do_sample}
        if request.do_sample:
            options.update(temperature=request.temperature, top_k=0, top_p=1.0)
        with torch.inference_mode():
            sequences = model.generate(
                **encoded, max_new_tokens=request.length,
                pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                use_cache=True, **options,
            )
        completion = sequences[0, encoded["input_ids"].shape[1]:]
        # No wrapper, forced prefix, punctuation insertion, trimming, or retries.
        text = tokenizer.decode(completion, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return {
        "generated_text": text, "checkpoint": adapter,
        "format_checks": format_checks(text), "format_reward": format_reward(text),
        "seed": request.seed,
    }


@router.get("/llm/health")
def health():
    return {
        "base_model": BASE_MODEL, "format": FORMAT_DESCRIPTION,
        "checkpoints": {name: (path / "adapter_model.safetensors").is_file() for name, path in (("sft", SFT_DIR), ("rl", RL_DIR))},
        "model_loaded": _ENGINE is not None,
    }


@router.post("/generate_with_llm")
def generate_with_llm(request: LLMGenerationRequest):
    return generate(request, "sft")


@router.post("/generate_with_rl")
def generate_with_rl(request: LLMGenerationRequest):
    return generate(request, "rl")
