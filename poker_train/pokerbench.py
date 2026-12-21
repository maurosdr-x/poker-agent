"""PokerBench (huggingface.co/datasets/RZ412/PokerBench): download, parse, score, prepare.

The dataset is 6-max NLHE, 100bb. Each example is {"instruction": <English prompt>, "output": <label>},
labels look like "fold", "check", "call", "bet 29", "raise 3.0". Pre-flop labels come from GTOWizard,
post-flop labels from a solver (WASM-Postflop). Only spots where one action has >50% GTO frequency
were kept, so the labels are deterministic (no mixed strategies).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO_ID = "RZ412/PokerBench"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data_train" / "pokerbench" / "raw"
PREP_DIR = ROOT / "data_train" / "pokerbench" / "sft"

FILES = {
    ("preflop", "train"): "preflop_60k_train_set_prompt_and_label.json",
    ("preflop", "test"): "preflop_1k_test_set_prompt_and_label.json",
    ("postflop", "train"): "postflop_500k_train_set_prompt_and_label.json",
    ("postflop", "test"): "postflop_10k_test_set_prompt_and_label.json",
}

AGGRESSIVE = {"bet", "raise", "allin"}
CLASSES = ["fold", "check", "call", "aggr"]  # action classes used for AA and for balancing

# Paper (arXiv 2501.08328, Table 2): EM / AA in %, overall = mean of pre-flop and post-flop.
PAPER_REFERENCE = {
    "Llama-3-8B fine-tuned": {"em": 78.26, "aa": 80.64, "pre_em": 80.10, "post_em": 76.52},
    "Llama-2-7B fine-tuned": {"em": 78.11, "aa": 79.91, "pre_em": 79.80, "post_em": 76.52},
    "Gemma-2B fine-tuned": {"em": 51.84, "aa": 62.74, "pre_em": 62.70, "post_em": 41.57},
    "GPT-4 5-shot": {"em": 53.55, "aa": 65.54, "pre_em": 55.00, "post_em": 52.18},
    "Llama-3-8B 5-shot": {"em": 26.02, "aa": 40.03, "pre_em": 37.77, "post_em": 14.96},
}


# ---------------------------------------------------------------- download / load

def download(splits=("train", "test"), sources=("preflop", "postflop"), raw_dir: Path = RAW_DIR) -> dict:
    """Fetch the JSON files (cached: files already in raw_dir are not downloaded again)."""
    from huggingface_hub import hf_hub_download  # lazy: only needed here

    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for source in sources:
        for split in splits:
            name = FILES[(source, split)]
            target = raw_dir / name
            if not target.exists():
                print(f"downloading {name} ...", flush=True)
                hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=str(raw_dir))
            paths[(source, split)] = target
    return paths


def load_split(source: str, split: str, raw_dir: Path = RAW_DIR) -> list[dict]:
    """Load one file as a list of normalized rows (downloads it if missing)."""
    path = raw_dir / FILES[(source, split)]
    if not path.exists():
        download(splits=(split,), sources=(source,), raw_dir=raw_dir)
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for i, r in enumerate(rows):
        instruction = clean_instruction(r["instruction"])
        act, amt = parse_action(r["output"])
        if act is None:
            raise ValueError(f"{path.name}[{i}]: unparseable label {r['output']!r}")
        out.append({
            "id": f"{source}-{split}-{i}",
            "source": source,
            "street": street_of(instruction),
            "instruction": instruction,
            "label": r["output"].strip(),
            "action": act,
            "amount": amt,
            "action_class": action_class(act),
        })
    return out


def clean_instruction(text: str) -> str:
    return text.strip()


def street_of(instruction: str) -> str:
    t = instruction.lower()
    if "the river comes" in t:
        return "river"
    if "the turn comes" in t:
        return "turn"
    if "the flop comes" in t:
        return "flop"
    return "preflop"


def fingerprint(instruction: str) -> str:
    return hashlib.sha1(" ".join(instruction.split()).encode()).hexdigest()[:16]


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- parsing / scoring

_ACTION_RE = re.compile(r"\b(fold|check|call|all[\s-]?in|raise|bet)\b(?:\s*(?:to\s*)?\$?(\d+(?:\.\d+)?))?", re.I)
_STRICT_RE = re.compile(r"^\s*(fold|check|call|all[\s-]?in|(?:raise|bet)\s+\d+(?:\.\d+)?)\s*\.?\s*$", re.I)


def parse_action(text: str) -> tuple[str | None, float | None]:
    """First action word in the text (+ amount for bet/raise). Returns (None, None) if there is none."""
    m = _ACTION_RE.search(text or "")
    if not m:
        return None, None
    act = m.group(1).lower()
    if act.startswith("all"):
        act = "allin"
    amt = float(m.group(2)) if (m.group(2) and act in ("bet", "raise")) else None
    return act, amt


def action_class(act: str | None) -> str | None:
    if act is None:
        return None
    return "aggr" if act in AGGRESSIVE else act


def score(pred_text: str, row: dict) -> dict:
    """EM = same action word and same amount (numeric compare: "raise 3" == "raise 3.0").
    AA = same action class, with bet/raise/allin merged into one class, as in the paper's 4 balanced
    classes (fold / check / call / bet-raise)."""
    act, amt = parse_action(pred_text)
    pred_class = action_class(act)
    aa = pred_class == row["action_class"]
    if row["amount"] is None:
        em = act == row["action"]
    else:
        em = act == row["action"] and amt is not None and abs(amt - row["amount"]) < 1e-6
    rel_err = None
    if aa and pred_class == "aggr" and amt is not None and row["amount"]:
        rel_err = abs(amt - row["amount"]) / row["amount"]
    return {
        "pred_action": act,
        "pred_amount": amt,
        "pred_class": pred_class,
        "parsed": act is not None,
        "strict": bool(_STRICT_RE.match(pred_text or "")),
        "em": bool(em),
        "aa": bool(aa),
        "amount_rel_err": rel_err,
    }


# ---------------------------------------------------------------- SFT dataset

def to_messages(instruction: str, answer: str | None = None, system_prompt: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
    msgs.append({"role": "user", "content": instruction})
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def _dedupe(rows: list[dict]) -> tuple[list[dict], dict]:
    """Drop exact duplicate prompts; drop every copy of a prompt that has conflicting labels."""
    by_fp: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_fp[r["fp"]].append(r)
    kept, dup, conflict = [], 0, 0
    for group in by_fp.values():
        labels = {(g["action"], g["amount"]) for g in group}
        if len(labels) > 1:
            conflict += len(group)
            continue
        dup += len(group) - 1
        kept.append(group[0])
    return kept, {"duplicates_dropped": dup, "conflicting_dropped": conflict}


def _sample(rows: list[dict], n: int, balance: bool, rng: random.Random) -> list[dict]:
    if n >= len(rows) and not balance:
        return list(rows)
    if not balance:
        return rng.sample(rows, n)
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["action_class"]].append(r)
    for g in by_class.values():
        rng.shuffle(g)
    quota = n // len(by_class)
    chosen = []
    for g in by_class.values():
        chosen += g[:quota]
    # classes with fewer than `quota` examples leave a shortfall: fill it from the leftovers
    leftovers = [r for g in by_class.values() for r in g[quota:]]
    rng.shuffle(leftovers)
    chosen += leftovers[: max(0, n - len(chosen))]
    return chosen


def prepare(out_dir: Path = PREP_DIR, raw_dir: Path = RAW_DIR, n_preflop: int = 30000, n_postflop: int = 80000,
            balance_preflop: bool = True, balance_postflop: bool = True, val_size: int = 1000,
            seed: int = 0, system_prompt: str | None = None) -> dict:
    """Build train.jsonl / val.jsonl in chat format: a 30k pre-flop + 80k post-flop subset, as in the paper.

    Both sources are resampled to balanced classes by default. (The paper kept pre-flop at its natural
    mix, but there "check" is 0.3% of the train set, only 200 examples, all BB vs an SB limp, while it is
    25% of the balanced test set. Balancing keeps all 200 and lifts bet/raise from ~12% to ~25%.)
    A class smaller than its quota contributes everything it has; the shortfall is filled at random.
    Train prompts with conflicting labels, and those that also appear in the test sets, are removed."""
    rng = random.Random(seed)
    download(raw_dir=raw_dir)
    test_fps = {fingerprint(r["instruction"]) for s in ("preflop", "postflop") for r in load_split(s, "test", raw_dir)}

    stats: dict = {"seed": seed, "sources": {}}
    picked: list[dict] = []
    for source, n, balance in (("preflop", n_preflop, balance_preflop), ("postflop", n_postflop, balance_postflop)):
        rows = load_split(source, "train", raw_dir)
        for r in rows:
            r["fp"] = fingerprint(r["instruction"])
        total = len(rows)
        rows, dd = _dedupe(rows)
        before = len(rows)
        rows = [r for r in rows if r["fp"] not in test_fps]
        sample = _sample(rows, min(n, len(rows)), balance, rng)
        stats["sources"][source] = {
            "raw": total, **dd, "test_overlap_dropped": before - len(rows), "available": len(rows),
            "sampled": len(sample), "balanced": balance,
            "class_mix_available": dict(Counter(r["action_class"] for r in rows)),
            "class_mix_sampled": dict(Counter(r["action_class"] for r in sample)),
            "raw_sha": file_sha(raw_dir / FILES[(source, "train")]),
        }
        picked += sample

    rng.shuffle(picked)
    val, train = picked[:val_size], picked[val_size:]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                rec = {k: r[k] for k in ("id", "fp", "source", "street", "label", "action", "amount", "action_class")}
                rec["messages"] = to_messages(r["instruction"], r["label"], system_prompt)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    stats.update({"train": len(train), "val": len(val), "system_prompt": system_prompt,
                  "street_mix_train": dict(Counter(r["street"] for r in train))})
    (out_dir / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
