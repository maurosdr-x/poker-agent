"""Supervised fine-tuning (LoRA) on Tinker.

Your machine runs this loop; the GPUs are Tinker's. Each step sends one batch with
forward_backward(cross_entropy) followed by optim_step(Adam). The next step is submitted before
the previous one's results are read, so the client never sits idle waiting on the network.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

from .chat import ChatFormat
from .pokerbench import PREP_DIR, ROOT, read_jsonl

RUNS_DIR = ROOT / "runs"


class BatchStream:
    """Deterministic order: epoch e uses permutation Random(seed+e). Any step can be rebuilt, so resume works."""

    def __init__(self, n: int, batch_size: int, seed: int):
        self.n, self.bs, self.seed = n, batch_size, seed
        self._perms: dict[int, list[int]] = {}

    def _perm(self, epoch: int) -> list[int]:
        if epoch not in self._perms:
            p = list(range(self.n))
            random.Random(self.seed + epoch).shuffle(p)
            self._perms = {epoch: p}  # keep only the current epoch in memory
        return self._perms[epoch]

    def batch(self, step: int) -> list[int]:
        out = []
        for pos in range(step * self.bs, (step + 1) * self.bs):
            out.append(self._perm(pos // self.n)[pos % self.n])
        return out


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    return base * max(0.0, 1 - (step - warmup) / max(1, total - warmup))  # linear decay to 0


def weighted_nll(fb_output, data) -> tuple[float, float]:
    """Sum of -logprob over completion tokens, and the number of those tokens."""
    total, count = 0.0, 0.0
    for out, d in zip(fb_output.loss_fn_outputs, data):
        lp = out["logprobs"].to_numpy()
        w = d.loss_fn_inputs["weights"].to_numpy()
        total += float(-(lp * w).sum())
        count += float(w.sum())
    return total, count


class Logger:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        run_dir.mkdir(parents=True, exist_ok=True)

    def log(self, file: str, rec: dict):
        with open(self.run_dir / file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def dry_run(args) -> None:
    """No Tinker calls: render a few examples with the model's tokenizer and estimate the token budget."""
    from transformers import AutoTokenizer  # lazy

    rows = read_jsonl(args.train)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    fmt = ChatFormat(tok, thinking=args.thinking)
    r = rows[0]
    msgs, ans = r["messages"][:-1], r["messages"][-1]["content"]
    print("=== PROMPT (as the model sees it) ===")
    print(fmt.prompt_text(msgs))
    print("=== COMPLETION (loss is computed only here) ===")
    print(repr(fmt.completion_text(msgs, ans)))
    print(f"end-of-turn / stop token: {fmt.end_token_id} = {tok.decode([fmt.end_token_id])!r}")
    sample = random.Random(0).sample(rows, min(500, len(rows)))
    lens, comp = [], []
    for s in sample:
        ids, w = fmt.example_ids(s["messages"][:-1], s["messages"][-1]["content"], args.max_length)
        lens.append(len(ids))
        comp.append(sum(w))
    mean_len, mean_comp = sum(lens) / len(lens), sum(comp) / len(comp)
    steps = total_steps(len(rows), args)
    tokens = steps * args.batch_size * mean_len
    print(f"\ntrain examples: {len(rows)} | mean tokens/example: {mean_len:.0f} (completion: {mean_comp:.1f}) | "
          f"max: {max(lens)}")
    print(f"steps: {steps} x batch {args.batch_size} = {steps * args.batch_size} examples "
          f"(~{steps * args.batch_size / len(rows):.2f} epochs) -> ~{tokens / 1e6:.1f}M tokens processed in training")
    print("Multiply by the per-token training price of the model on Tinker to estimate the cost.")


def total_steps(n: int, args) -> int:
    return args.max_steps or math.ceil(args.epochs * n / args.batch_size)


def train(args) -> None:
    if args.dry_run:
        return dry_run(args)

    import tinker  # lazy
    from tinker import types

    from .evaluate import run_eval

    train_rows, val_rows = read_jsonl(args.train), read_jsonl(args.val)
    service = tinker.ServiceClient()
    if args.resume:
        tc = service.create_training_client_from_state(args.resume).result()
    else:
        tc = service.create_lora_training_client(base_model=args.base_model, rank=args.rank, seed=args.seed).result()
    fmt = ChatFormat(tc.get_tokenizer(), thinking=args.thinking)

    name = args.name or time.strftime("sft-%Y%m%d-%H%M%S")
    log = Logger(RUNS_DIR / name)
    steps = total_steps(len(train_rows), args)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k != "func"}
    config.update({"total_steps": steps, "n_train": len(train_rows), "n_val": len(val_rows),
                   "end_token_id": fmt.end_token_id})
    if args.start_step == 0:
        (log.run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"run {name}: {len(train_rows)} train / {len(val_rows)} val, {steps} steps of {args.batch_size}")
    try:
        print(f"console: {tc.get_console_url()}")
    except Exception:
        pass

    stream = BatchStream(len(train_rows), args.batch_size, args.seed)
    val_nll_rows = val_rows[: args.val_nll_n]
    val_gen_rows = val_rows[: args.val_gen_n]

    def make_data(indices):
        rs = [train_rows[i] for i in indices]
        return [fmt.datum(r["messages"][:-1], r["messages"][-1]["content"], args.max_length) for r in rs]

    def finish(pending):
        step, fb, opt, data, lr, t0 = pending
        nll, cnt = weighted_nll(fb.result(), data)
        opt.result()
        rec = {"step": step + 1, "lr": lr, "train_nll": nll / max(1, cnt), "completion_tokens": cnt,
               "sec": round(time.time() - t0, 2)}
        log.log("metrics.jsonl", rec)
        if (step + 1) % args.log_every == 0 or step == 0:
            print(f"step {step + 1}/{steps}  lr {lr:.2e}  train_nll {rec['train_nll']:.4f}  ({rec['sec']}s)", flush=True)

    def validate(step):
        rec = {"step": step}
        if val_nll_rows:
            tot = cnt = 0.0
            for i in range(0, len(val_nll_rows), args.batch_size):
                chunk = val_nll_rows[i:i + args.batch_size]
                data = [fmt.datum(r["messages"][:-1], r["messages"][-1]["content"], args.max_length) for r in chunk]
                t, c = weighted_nll(tc.forward(data, "cross_entropy").result(), data)
                tot, cnt = tot + t, cnt + c
            rec["val_nll"] = tot / max(1, cnt)
        if val_gen_rows:
            sc = tc.save_weights_and_get_sampling_client(name=f"{name}-val-{step:06d}").result()
            rows = [{"instruction": r["messages"][-2]["content"], **r} for r in val_gen_rows]
            first = val_gen_rows[0]["messages"][0]
            system = first["content"] if first["role"] == "system" else None
            _, summ = run_eval(sc, fmt, rows, system, max_tokens=16, concurrency=args.concurrency)
            rec["val_em"] = summ["all_micro"]["em"]["value"]
            rec["val_aa"] = summ["all_micro"]["aa"]["value"]
            rec["val_parsed"] = summ["all_micro"]["parsed"]["value"]
        log.log("val.jsonl", rec)
        print("  validation: " + "  ".join(f"{k} {v:.4f}" for k, v in rec.items() if k != "step"), flush=True)

    def save(step, final=False):
        tag = "final" if final else f"{step:06d}"
        state = tc.save_state(f"{name}-state-{tag}").result().path
        rec = {"step": step, "state_path": state}
        if final:
            rec["sampler_path"] = tc.save_weights_for_sampler(f"{name}-final").result().path
        log.log("checkpoints.jsonl", rec)
        print(f"  checkpoint: {rec}", flush=True)
        return rec

    if args.start_step == 0 and args.eval_every:
        validate(0)  # the baseline before any update

    pending = None
    for step in range(args.start_step, steps):
        lr = lr_at(step, steps, args.lr, args.warmup_steps)
        data = make_data(stream.batch(step))
        t0 = time.time()
        fb = tc.forward_backward(data, "cross_entropy")
        opt = tc.optim_step(types.AdamParams(learning_rate=lr))
        if pending:
            finish(pending)  # read step-1 while this step is already queued
        pending = (step, fb, opt, data, lr, t0)
        done = step + 1
        if (args.eval_every and done % args.eval_every == 0) or (args.save_every and done % args.save_every == 0):
            finish(pending)
            pending = None
            if args.save_every and done % args.save_every == 0 and done != steps:
                save(done)
            if args.eval_every and done % args.eval_every == 0 and done != steps:
                validate(done)
    if pending:
        finish(pending)

    if args.eval_every:
        validate(steps)
    final = save(steps, final=True)
    print("\nDone. Evaluate the final checkpoint with:")
    print(f"  python -m poker_train eval --model-path {final['sampler_path']} --name {name}")
    print("and the general poker harness with:")
    print(f"  python -m poker_evals run --agent tinker --model-path {final['sampler_path']} --name {name}")
