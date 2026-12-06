"""LLM backends. All expose .chat(messages, temperature, max_tokens) -> str and token counters.

Backends
  hf     : HuggingFace transformers + bitsandbytes 4-bit NF4 (QLoRA-style quantization, L12). Works on any T4.
  vllm   : vLLM with an AWQ/GPTQ checkpoint. Much faster; may not support every GPU/driver combo.
  ollama : local Ollama server (Mac M-series GPU via Metal), GGUF 4-bit weights
  openai : any OpenAI-compatible endpoint (e.g. Gemini's OpenAI-compatible API, Groq, a local server).
  mock   : scripted responses for offline tests.
"""
from __future__ import annotations

import os
import time
from typing import Callable, List, Dict

Messages = List[Dict[str, str]]


class BaseLLM:
    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.calls = 0

    def chat(self, messages: Messages, temperature: float = 0.7, max_tokens: int = 256) -> str:
        raise NotImplementedError

    def usage(self) -> Dict[str, int]:
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens, "calls": self.calls}


class HFLLM(BaseLLM):
    def __init__(self, model: str, load_in_4bit: bool = True, max_input_tokens: int = 6144):
        super().__init__()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        kwargs = {"device_map": "auto"}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        self.model.eval()
        self.max_input_tokens = max_input_tokens

    def chat(self, messages, temperature=0.7, max_tokens=256):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt", truncation=True, max_length=self.max_input_tokens).to(self.model.device)
        gen_kwargs = dict(max_new_tokens=max_tokens, pad_token_id=self.tok.eos_token_id)
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with self.torch.no_grad():
            out = self.model.generate(**ids, **gen_kwargs)
        new = out[0, ids["input_ids"].shape[1]:]
        self.prompt_tokens += int(ids["input_ids"].shape[1])
        self.completion_tokens += int(new.shape[0])
        self.calls += 1
        return self.tok.decode(new, skip_special_tokens=True).strip()


class VLLMLLM(BaseLLM):
    def __init__(self, model: str, max_model_len: int = 8192, gpu_memory_utilization: float = 0.88):
        super().__init__()
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.llm = LLM(model=model, dtype="half", max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True)

    def chat(self, messages, temperature=0.7, max_tokens=256):
        sp = self.SamplingParams(temperature=temperature, top_p=0.95 if temperature > 0 else 1.0, max_tokens=max_tokens)
        out = self.llm.chat(messages, sp, use_tqdm=False)[0]
        self.prompt_tokens += len(out.prompt_token_ids)
        self.completion_tokens += len(out.outputs[0].token_ids)
        self.calls += 1
        return out.outputs[0].text.strip()


class OpenAILLM(BaseLLM):
    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "OPENAI_API_KEY",
                 min_interval_s: float = 0.0):
        super().__init__()
        from openai import OpenAI

        # local servers (Ollama, LM Studio) ignore the key, but the client needs a non-empty one
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env) or "local")
        self.model = model
        self.min_interval_s = min_interval_s  # respect free-tier rate limits
        self._last = 0.0

    def chat(self, messages, temperature=0.7, max_tokens=256):
        for attempt in range(8):
            wait = self.min_interval_s - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last = time.time()
                r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                        temperature=temperature, max_tokens=max_tokens)
                if r.usage:
                    self.prompt_tokens += r.usage.prompt_tokens
                    self.completion_tokens += r.usage.completion_tokens
                self.calls += 1
                return (r.choices[0].message.content or "").strip()
            except Exception as e:  # rate limits / transient errors
                time.sleep(min(60, 2 ** attempt))
                last_err = e
        raise RuntimeError(f"OpenAI-compatible call failed: {last_err}")


class MockLLM(BaseLLM):
    """Calls a user function(messages) -> str. For tests."""

    def __init__(self, fn: Callable[[Messages], str]):
        super().__init__()
        self.fn = fn

    def chat(self, messages, temperature=0.7, max_tokens=256):
        self.calls += 1
        self.prompt_tokens += sum(len(m["content"].split()) for m in messages)
        out = self.fn(messages)
        self.completion_tokens += len(out.split())
        return out


def make_llm(backend: str, model: str, **kw) -> BaseLLM:
    if backend == "hf":
        return HFLLM(model, **kw)
    if backend == "vllm":
        return VLLMLLM(model, **kw)
    if backend == "openai":
        return OpenAILLM(model, **kw)
    if backend == "ollama":  # Apple Silicon / any laptop: Ollama's OpenAI-compatible server
        kw.setdefault("base_url", "http://localhost:11434/v1")
        return OpenAILLM(model, **kw)
    raise ValueError(f"unknown backend {backend}")
