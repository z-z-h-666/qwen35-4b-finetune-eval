# Copyright 2026 the LlamaFactory team.
# Licensed under the Apache License, Version 2.0 (the "License").

"""Compare adapter strengths in one Hugging Face/NF4 model using greedy decoding."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from smile_behavior_cases import CASES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = (
    "task_pay",
    "task_sequence",
    "task_remainder",
    "empathy_boundary",
    "empathy_grief",
    "inquiry_multi_known",
    "inquiry_no_question",
    "context_focus",
    "holdout_inquiry_known",
    "holdout_no_question",
)


def read_system_prompt(modelfile):
    _, opening, body = modelfile.read_text(encoding="utf-8").partition('SYSTEM """\n')
    prompt, closing, _ = body.partition('\n"""')
    if not opening or not closing or not prompt.strip():
        raise ValueError(f"No multiline SYSTEM prompt in {modelfile}")
    return prompt.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/hf-scales"))
    parser.add_argument("--modelfile", type=Path, default=PROJECT_ROOT / "Modelfile")
    parser.add_argument("--scale", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--case", action="append", choices=[case["id"] for case in CASES])
    args = parser.parse_args()

    if any(not math.isfinite(scale) or scale < 0 for scale in args.scale):
        parser.error("--scale values must be finite and nonnegative")
    adapter_weights = args.adapter / "adapter_model.safetensors"
    if not adapter_weights.is_file() or not (args.adapter / "adapter_config.json").is_file():
        parser.error("--adapter must contain adapter_model.safetensors and adapter_config.json")
    output = args.out / "hf_scales.jsonl"
    if output.exists():
        parser.error(f"{output} exists. Select a fresh --out directory.")
    system = read_system_prompt(args.modelfile)
    selected_cases = [case for case in CASES if case["id"] in (args.case or DEFAULT_CASES)]

    import torch
    from llamafactory.chat import ChatModel
    from peft.tuners.lora.layer import LoraLayer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("NF4 inference requires a CUDA GPU with bfloat16 support")
    chat = ChatModel(
        {
            "model_name_or_path": args.base,
            "adapter_name_or_path": str(args.adapter.resolve()),
            "finetuning_type": "lora",
            "template": "qwen3_5",
            "enable_thinking": False,
            "infer_backend": "huggingface",
            "infer_dtype": "bfloat16",
            "quantization_bit": 4,
            "quantization_method": "bnb",
            "use_unsloth": False,
            "max_new_tokens": 256,
            "do_sample": False,
        }
    )
    layers = [module for module in chat.engine.model.modules() if isinstance(module, LoraLayer)]
    if not layers or any(not layer.active_adapters for layer in layers):
        raise RuntimeError("No active LoRA adapter in one or more layers")
    with adapter_weights.open("rb") as handle:
        adapter_hash = hashlib.file_digest(handle, "sha256").hexdigest()

    args.out.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        metadata = {
            "base": args.base,
            "torch": torch.__version__,
            "quantization": "bitsandbytes NF4, bfloat16 compute",
            "generation": "greedy, thinking disabled, max_new_tokens=256",
            "system_sha256": hashlib.sha256(system.encode()).hexdigest(),
            "lora_layers": len(layers),
            "adapter_sha256": adapter_hash,
        }
        (args.out / "hf_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for scale in dict.fromkeys(args.scale):
            for layer in layers:
                for adapter in layer.active_adapters:
                    layer.set_scale(adapter, scale)
            for case in selected_cases:
                start = time.monotonic()
                with torch.inference_mode():
                    response = chat.chat(
                        case["messages"], system=system, do_sample=False, max_new_tokens=256, repetition_penalty=1.0
                    )[0]
                record = {
                    "case": case,
                    "scale": scale,
                    "answer": response.response_text,
                    "tokens": response.response_length,
                    "finish_reason": response.finish_reason,
                    "seconds": round(time.monotonic() - start, 3),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"{case['id']} | {scale:g}x | {response.response_length} tokens", flush=True)


if __name__ == "__main__":
    main()
