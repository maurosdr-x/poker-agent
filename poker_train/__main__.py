"""CLI:  python -m poker_train {download,prepare,train,eval,compare,models} ..."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

from .pokerbench import PREP_DIR, RAW_DIR

# tinker imports pydantic.v1 shims that warn on Python 3.14+; harmless noise
warnings.filterwarnings("ignore", message=".*Pydantic V1.*")

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"  # Qwen3-8B stopped being sampleable on Tinker (seen 2026-12-20)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="poker_train", description="SFT on PokerBench with Tinker")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="download PokerBench JSON files (~630 MB with the train sets)")
    d.add_argument("--test-only", action="store_true")
    d.add_argument("--raw-dir", type=Path, default=RAW_DIR)

    pr = sub.add_parser("prepare", help="build train.jsonl / val.jsonl in chat format")
    pr.add_argument("--n-preflop", type=int, default=30000)
    pr.add_argument("--n-postflop", type=int, default=80000)
    pr.add_argument("--no-balance-preflop", action="store_true", help="keep pre-flop at its natural class mix (as in the paper)")
    pr.add_argument("--no-balance-postflop", action="store_true", help="keep post-flop at its natural class mix")
    pr.add_argument("--val-size", type=int, default=1000)
    pr.add_argument("--system-prompt", default=None, help="optional system message (PokerBench prompts are self-contained)")
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--out-dir", type=Path, default=PREP_DIR)
    pr.add_argument("--raw-dir", type=Path, default=RAW_DIR)

    t = sub.add_parser("train", help="LoRA SFT on Tinker")
    t.add_argument("--base-model", default=DEFAULT_MODEL)
    t.add_argument("--train", type=Path, default=PREP_DIR / "train.jsonl")
    t.add_argument("--val", type=Path, default=PREP_DIR / "val.jsonl")
    t.add_argument("--rank", type=int, default=32, help="LoRA rank")
    t.add_argument("--lr", type=float, default=2e-4, help="LoRA needs a much higher LR than full fine-tuning")
    t.add_argument("--warmup-steps", type=int, default=20)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--epochs", type=float, default=1.0)
    t.add_argument("--max-steps", type=int, default=None, help="overrides --epochs")
    t.add_argument("--max-length", type=int, default=1024, help="tokens per example (prompt is cut from the left)")
    t.add_argument("--thinking", action="store_true", help="keep the chat template's thinking mode on (Qwen3)")
    t.add_argument("--eval-every", type=int, default=100, help="0 disables validation")
    t.add_argument("--val-nll-n", type=int, default=500, help="val examples for the NLL check")
    t.add_argument("--val-gen-n", type=int, default=200, help="val examples answered by sampling (EM/AA)")
    t.add_argument("--save-every", type=int, default=200, help="save a resumable state every N steps")
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--concurrency", type=int, default=64)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--name", help="run name (folder under runs/)")
    t.add_argument("--resume", help="tinker://... state path from runs/<name>/checkpoints.jsonl")
    t.add_argument("--start-step", type=int, default=0, help="with --resume: the step that state was saved at")
    t.add_argument("--dry-run", action="store_true", help="no Tinker calls: show the rendered example and token budget")

    e = sub.add_parser("eval", help="EM / AA on the official PokerBench test sets")
    e.add_argument("--model-path", help="tinker://.../sampler_weights/... (your fine-tune)")
    e.add_argument("--base-model", help="a base model name, for the baseline before training")
    e.add_argument("--split", choices=["both", "preflop", "postflop"], default="both")
    e.add_argument("--limit", type=int, default=None, help="random subset of N items per split (quick check)")
    e.add_argument("--max-tokens", type=int, default=16)
    e.add_argument("--temperature", type=float, default=0.0)
    e.add_argument("--thinking", action="store_true")
    e.add_argument("--system-prompt", default=None, help="use the same one as in prepare, if any")
    e.add_argument("--concurrency", type=int, default=64)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--name", help="results go to results/pokerbench-<name>/")

    c = sub.add_parser("compare", help="table of EM/AA across eval runs")
    c.add_argument("runs", nargs="+", type=Path)

    sub.add_parser("models", help="list the models Tinker offers (needs auth)")

    a = p.parse_args(argv)
    if a.cmd == "download":
        from .pokerbench import download
        paths = download(splits=("test",) if a.test_only else ("train", "test"), raw_dir=a.raw_dir)
        for path in paths.values():
            print(path)
    elif a.cmd == "prepare":
        from .pokerbench import prepare
        stats = prepare(a.out_dir, a.raw_dir, a.n_preflop, a.n_postflop, not a.no_balance_preflop,
                        not a.no_balance_postflop, a.val_size, a.seed, a.system_prompt)
        print(json.dumps(stats, indent=2))
        print(f"\nwritten to {a.out_dir}")
    elif a.cmd == "train":
        from .train import train
        train(a)
    elif a.cmd == "eval":
        from .evaluate import evaluate_cli
        evaluate_cli(a)
    elif a.cmd == "compare":
        from .evaluate import compare_cli
        print(compare_cli(a.runs))
    elif a.cmd == "models":
        import tinker
        caps = tinker.RestClient().get_server_capabilities().result()
        for m in caps.supported_models:
            print(f"{m.model_name}  ctx={m.max_context_length}  trainable={m.trainable}  sampleable={m.sampleable}")


if __name__ == "__main__":
    main()
