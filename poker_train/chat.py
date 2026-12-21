"""Chat formatting: the SAME rendering must be used in training and at inference.

Tokens come from the model's own chat template (tokenizer.apply_chat_template). The completion
(what the loss is computed on) is "everything the full conversation adds after the generation
prompt": the answer plus the template's end-of-turn token. That makes the stop token at sampling
time exactly the token the model was trained to emit.
"""

from __future__ import annotations


class ChatFormat:
    def __init__(self, tokenizer, thinking: bool = False):
        self.tok = tokenizer
        self.thinking = thinking
        probe = [{"role": "user", "content": "x"}]
        self.end_token_id = self.completion_ids(probe, "fold")[-1]

    def _render(self, messages: list[dict], add_generation_prompt: bool) -> str:
        # enable_thinking is read by Qwen3-style templates and ignored by the others
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            enable_thinking=self.thinking)

    def prompt_text(self, messages: list[dict]) -> str:
        return self._render(messages, add_generation_prompt=True)

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        return self.tok.encode(self.prompt_text(messages), add_special_tokens=False)

    def completion_text(self, messages: list[dict], answer: str) -> str:
        prompt = self.prompt_text(messages)
        full = self._render(messages + [{"role": "assistant", "content": answer}], add_generation_prompt=False)
        if not full.startswith(prompt):
            raise ValueError(
                "chat template is not prefix-consistent: the rendered conversation does not start with the "
                "generation prompt. Check thinking mode (--thinking) or use another base model.\n"
                f"--- prompt tail: {prompt[-120:]!r}\n--- full tail: {full[-160:]!r}")
        # drop trailing whitespace after the end-of-turn token (e.g. Qwen's "<|im_end|>\n")
        return full[len(prompt):].rstrip()

    def completion_ids(self, messages: list[dict], answer: str) -> list[int]:
        return self.tok.encode(self.completion_text(messages, answer), add_special_tokens=False)

    def example_ids(self, messages: list[dict], answer: str, max_length: int | None = None) -> tuple[list[int], list[float]]:
        """Token ids of prompt+completion and per-token loss weights (0 on the prompt, 1 on the completion)."""
        p = self.prompt_ids(messages)
        c = self.completion_ids(messages, answer)
        ids, weights = p + c, [0.0] * len(p) + [1.0] * len(c)
        if max_length and len(ids) > max_length:
            # keep the end (the answer); a truncated prompt is still better than a dropped example
            ids, weights = ids[-max_length:], weights[-max_length:]
        return ids, weights

    def datum(self, messages: list[dict], answer: str, max_length: int | None = None):
        """Next-token-prediction Datum: input = ids[:-1], targets = ids[1:], weights shifted the same way."""
        from tinker import types  # lazy

        ids, weights = self.example_ids(messages, answer, max_length)
        return types.Datum(
            model_input=types.ModelInput.from_ints(ids[:-1]),
            loss_fn_inputs={"target_tokens": ids[1:], "weights": weights[1:]},
        )
