"""Agents: the thing being evaluated.

Every agent implements respond(task, item, prompt) -> str (the raw text answer).
LLM agents only look at the prompt; the reference agents (random / oracle) use the
task to produce a floor and a ceiling, which also validates the harness itself.
"""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request

SYSTEM_PROMPT = (
    "You are a strong poker player and a careful poker math assistant. "
    "Think step by step if useful, then give your final answer on the last line, "
    "exactly in the requested 'ANSWER:' format."
)


class Agent:
    name = "agent"
    parallel_safe = True

    def respond(self, task, item: dict, prompt: str) -> str | tuple[str, dict]:
        """Return the raw text, or (text, meta) with meta like {"truncated": bool, "tokens": int}."""
        raise NotImplementedError

    def describe(self) -> dict:
        return {"agent": self.name}


class RandomAgent(Agent):
    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def respond(self, task, item, prompt):
        # seeded per item so results don't depend on thread scheduling
        return task.random_response(item, random.Random(f"{self.seed}:{item['id']}"))


class OracleAgent(Agent):
    name = "oracle"

    def respond(self, task, item, prompt):
        return task.oracle_response(item)


class OpenAICompatAgent(Agent):
    """Any OpenAI-compatible /chat/completions server: Ollama, vLLM, LM Studio, llama.cpp, OpenAI..."""

    name = "openai"

    def __init__(self, model: str, base_url: str, api_key: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 512, timeout: float = 120.0, system_prompt: str = SYSTEM_PROMPT,
                 retries: int = 3):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.system_prompt = system_prompt
        self.retries = retries

    def respond(self, task, item, prompt):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        last_err = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                choice = data["choices"][0]
                return choice["message"].get("content") or "", {"truncated": choice.get("finish_reason") == "length"}
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"request failed after {self.retries} attempts: {last_err}")

    def describe(self):
        return {"agent": self.name, "model": self.model, "base_url": self.base_url,
                "temperature": self.temperature, "max_tokens": self.max_tokens}


class HFAgent(Agent):
    """Local Hugging Face model (pip install transformers torch). Point it at a checkpoint folder."""

    name = "hf"
    parallel_safe = False

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 512,
                 system_prompt: str = SYSTEM_PROMPT, device: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy import

        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto",
                                                          device_map=device or "auto")

    def respond(self, task, item, prompt):
        msgs = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.model.device)
        gen = {"max_new_tokens": self.max_tokens, "pad_token_id": self.tok.eos_token_id}
        if self.temperature > 0:
            gen.update(do_sample=True, temperature=self.temperature)
        else:
            gen.update(do_sample=False)
        out = self.model.generate(ids, **gen)
        return self.tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    def describe(self):
        return {"agent": self.name, "model": self.model_name, "temperature": self.temperature,
                "max_tokens": self.max_tokens}


class TinkerAgent(Agent):
    """Sample from a model on Tinker (pip install tinker). Auth: `tinker auth login` or TINKER_API_KEY.

    Use `model` for a base model (e.g. Qwen/Qwen3.5-4B) or `model_path` for your own checkpoint
    (tinker://<run-id>/sampler_weights/<name>) to evaluate a fine-tune.
    """

    name = "tinker"

    def __init__(self, model: str | None = None, model_path: str | None = None, temperature: float = 0.0,
                 max_tokens: int = 512, thinking: bool = False, system_prompt: str = SYSTEM_PROMPT,
                 seed: int | None = None):
        import tinker  # lazy import
        from tinker import types

        self.types = types
        self.model, self.model_path = model, model_path
        self.temperature, self.max_tokens, self.thinking = temperature, max_tokens, thinking
        self.system_prompt, self.seed = system_prompt, seed
        service = tinker.ServiceClient()
        self.client = service.create_sampling_client(base_model=model, model_path=model_path).result()
        self.tok = self.client.get_tokenizer()

    def respond(self, task, item, prompt):
        msgs = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=self.thinking,
                                           tokenize=True, return_dict=False)
        params = self.types.SamplingParams(max_tokens=self.max_tokens, temperature=self.temperature,
                                           stop=[self.tok.eos_token_id], seed=self.seed)
        res = self.client.sample(prompt=self.types.ModelInput.from_ints(ids), num_samples=1,
                                 sampling_params=params).result()
        seq = res.sequences[0]
        text = self.tok.decode(seq.tokens, skip_special_tokens=True)
        return text, {"truncated": getattr(seq, "stop_reason", None) == "length", "tokens": len(seq.tokens)}

    def describe(self):
        return {"agent": self.name, "model": self.model_path or self.model, "thinking": self.thinking,
                "temperature": self.temperature, "max_tokens": self.max_tokens}


def make_agent(args) -> Agent:
    kind = args.agent
    if kind == "random":
        return RandomAgent(seed=args.seed)
    if kind == "oracle":
        return OracleAgent()
    if kind in ("openai", "ollama"):
        if not args.model:
            raise SystemExit("--model is required for this agent")
        base = args.base_url or ("http://localhost:11434/v1" if kind == "ollama" else "https://api.openai.com/v1")
        return OpenAICompatAgent(args.model, base, temperature=args.temperature, max_tokens=args.max_tokens)
    if kind == "tinker":
        if not (args.model or getattr(args, "model_path", None)):
            raise SystemExit("--model (base model) or --model-path (tinker://...) is required")
        return TinkerAgent(args.model, getattr(args, "model_path", None), temperature=args.temperature,
                           max_tokens=args.max_tokens, thinking=getattr(args, "thinking", False))
    if kind == "hf":
        if not args.model:
            raise SystemExit("--model is required for this agent")
        return HFAgent(args.model, temperature=args.temperature, max_tokens=args.max_tokens)
    raise SystemExit(f"unknown agent: {kind}")
