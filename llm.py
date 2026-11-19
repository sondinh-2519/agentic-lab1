"""Updated lightweight wrapper around Hugging Face chat models using OpenVINO, 
with GPU acceleration through DP4A on supported Intel Iris Xe and Arc integrated GPUs.

The wrapper automatically prefers GPU execution on compatible Intel systems 
(including supported 11th-generation and newer processors), 
provided the integrated GPU, graphics driver, and OpenVINO runtime support the required capabilities.

Intel Core Ultra systems with integrated Arc graphics also support DP4A acceleration. 
However, standard Core Ultra integrated Arc GPUs do not support XMX matrix multiplication. 
XMX is available on supported discrete Intel Arc GPUs."""

from __future__ import annotations

import time
from pathlib import Path

import openvino as ov
from optimum.intel import OVModelForCausalLM, OVWeightQuantizationConfig
from transformers import AutoTokenizer

from config import DEVICE, MAX_NEW_TOKENS, MODEL_ID

OV_MODEL_CACHE_ROOT = Path(".ov_models")
OV_KERNEL_CACHE_DIR = Path(".ov_kernel_cache")


def pick_device() -> str:
    """Choose OpenVINO GPU (e.g., Iris Xe) if available, otherwise CPU."""
    if DEVICE:
        return DEVICE.upper()
    core = ov.Core()
    if any(d.startswith("GPU") for d in core.available_devices):
        return "GPU"
    return "CPU"


def cut_at_stop(text: str, stop: list[str] | None) -> str:
    """Return text up to (not including) the first stop string it contains."""
    if not stop:
        return text
    positions = [text.find(s) for s in stop if s in text]
    return text[: min(positions)] if positions else text


class LocalLLM:
    """Loads an OpenVINO-quantized causal LM once and answers chat messages with it."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        bits: int = 8,  # Use 4 for best Iris Xe bandwidth speed, or 8 for pure INT8
    ):
        self.device = (device or pick_device()).upper()
        self.model_id = model_id
        self.last_stats: dict = {}

        OV_KERNEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ov_config = {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "INFERENCE_PRECISION_HINT": "f16",
            # Group size 32 enables dynamic FP16->INT8 activation quantization
            # for DP4A MatMul kernels on non-XMX Intel GPUs (Iris Xe 96EU).
            "DYNAMIC_QUANTIZATION_GROUP_SIZE": "32",
            "KV_CACHE_PRECISION": "u8",
            "CACHE_DIR": str(OV_KERNEL_CACHE_DIR),
        }

        safe_name = model_id.replace("/", "--") + f"-int{bits}-sym"
        ov_dir = OV_MODEL_CACHE_ROOT / safe_name

        if (ov_dir / "openvino_model.xml").exists():
            print(f"Loading cached OpenVINO IR from {ov_dir} on {self.device} ...")
            self.tokenizer = AutoTokenizer.from_pretrained(ov_dir)
            self.model = OVModelForCausalLM.from_pretrained(
                ov_dir,
                device=self.device,
                ov_config=ov_config,
            )
        else:
            print(f"Exporting & quantizing {model_id} (INT{bits} sym) for {self.device} ...")
            q_config = (
                OVWeightQuantizationConfig(bits=4, sym=True, group_size=128, ratio=1.0)
                if bits == 4
                else OVWeightQuantizationConfig(bits=8, sym=True)
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            self.model = OVModelForCausalLM.from_pretrained(
                model_id,
                export=True,
                quantization_config=q_config,
                device=self.device,
                ov_config=ov_config,
            )
            ov_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(ov_dir)
            self.tokenizer.save_pretrained(ov_dir)

    def chat(
        self,
        messages: list[dict],
        max_new_tokens: int = MAX_NEW_TOKENS,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> str:
        """Generate the assistant's reply to a list of chat messages."""
        # Keep inputs on CPU; OpenVINO transfers tensors to GPU internally.
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        prompt_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        if stop:
            gen_kwargs["stop_strings"] = stop
            gen_kwargs["tokenizer"] = self.tokenizer

        t0 = time.perf_counter()
        output_ids = self.model.generate(**inputs, **gen_kwargs)
        elapsed = time.perf_counter() - t0

        new_tokens = output_ids[0, prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        self.last_stats = {
            "prompt_tokens": int(prompt_len),
            "new_tokens": int(len(new_tokens)),
            "seconds": round(elapsed, 2),
            "tokens_per_second": round(len(new_tokens) / elapsed, 1) if elapsed > 0 else 0.0,
        }
        return cut_at_stop(text, stop).strip()

# Default code to use nvidia gpu or cpu 
'''A small wrapper around a Hugging Face chat model that runs on your own computer.

Exercise 1.2: complete LocalLLM.chat().
"""
"""from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import DEVICE, DTYPE, MAX_NEW_TOKENS, MODEL_ID


def pick_device() -> tuple[str, torch.dtype]:
    """Choose the best available device and a dtype that works well on it."""
    if DEVICE:
        return DEVICE, {"cuda": torch.bfloat16, "mps": torch.float16}.get(DEVICE, torch.float32)
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def cut_at_stop(text: str, stop: list[str] | None) -> str:
    """Return text up to (not including) the first stop string it contains."""
    if not stop:
        return text
    positions = [text.find(s) for s in stop if s in text]
    return text[: min(positions)] if positions else text


class LocalLLM:
    """Loads a causal language model once and answers chat messages with it."""

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        auto_device, auto_dtype = pick_device()
        self.device = device or auto_device
        dtype = getattr(torch, DTYPE) if DTYPE else auto_dtype
        self.model_id = model_id
        print(f"Loading {model_id} on {self.device} ({dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(self.device)
        self.model.eval()
        self.last_stats: dict = {}

    def chat(
        self,
        messages: list[dict],
        max_new_tokens: int = MAX_NEW_TOKENS,
        stop: list[str] | None = None,
        temperature: float = 0.0,
    ) -> str:
        """Generate the assistant's reply to a list of chat messages.

        messages:   [{"role": "system" | "user" | "assistant", "content": "..."}, ...]
        stop:       strings that end the reply early (they are not included in the result)
        temperature: 0.0 = always pick the most likely token (deterministic);
                     higher values = more random replies.
        Also stores timing information in self.last_stats.
        """
        # TODO 1.2: turn the messages into model inputs with the chat template, generate, and decode ONLY the new tokens.
        # HINT: self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        # HINT: self.model.generate(**inputs, max_new_tokens=..., do_sample=..., stop_strings=stop, tokenizer=self.tokenizer)
        # HINT: the output contains the prompt tokens followed by the new tokens.
        raise NotImplementedError("TODO 1.2 (see the comment above)")

        self.last_stats = {
            "prompt_tokens": int(prompt_len),
            "new_tokens": int(len(new_tokens)),
            "seconds": round(elapsed, 2),
            "tokens_per_second": round(len(new_tokens) / elapsed, 1) if elapsed > 0 else 0.0,
        }
        return cut_at_stop(text, stop).strip()'''
