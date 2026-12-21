"""Evaluate a model on the PokerBench test sets: Exact Match (EM) and Action Accuracy (AA).

Used standalone (python -m poker_train eval) and by the trainer for quick validation checks.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from poker_evals.stats import mean_ci, rate_ci

from .pokerbench import CLASSES, PAPER_REFERENCE, ROOT, load_split, score, to_messages

RESULTS_DIR = ROOT / "results"


def sample_answers(sampling_client, fmt, prompts: list[list[dict]], max_tokens: int = 16, temperature: float = 0.0,
                   concurrency: int = 64, seed: int | None = None, progress: bool = False) -> list[dict]:
    """Greedy (temperature 0) answers for a list of chat prompts. Requests go out in windows of
    `concurrency` futures, so Tinker can run them in parallel."""
    from tinker import types  # lazy

    params = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=[fmt.end_token_id], seed=seed)
    out: list[dict] = []
    t0 = time.time()
    for start in range(0, len(prompts), concurrency):
        window = prompts[start:start + concurrency]
        futures = [sampling_client.sample(prompt=types.ModelInput.from_ints(fmt.prompt_ids(m)), num_samples=1,
                                          sampling_params=params) for m in window]
        for fut in futures:
            seq = fut.result().sequences[0]
            out.append({"text": fmt.tok.decode(seq.tokens, skip_special_tokens=True).strip(),
                        "truncated": str(getattr(seq, "stop_reason", "")).endswith("length")})
        if progress:
            done = len(out)
            print(f"  {done}/{len(prompts)}  ({done / max(1e-9, time.time() - t0):.1f}/s)", flush=True)
    return out


def summarize(rows: list[dict]) -> dict:
    """rows: dicts with source/street/action_class + score() fields."""
    def block(rs):
        rel = [r["amount_rel_err"] for r in rs if r["amount_rel_err"] is not None]
        return {
            "n": len(rs),
            "em": rate_ci(sum(r["em"] for r in rs), len(rs)),
            "aa": rate_ci(sum(r["aa"] for r in rs), len(rs)),
            "parsed": rate_ci(sum(r["parsed"] for r in rs), len(rs)),
            "strict_format": rate_ci(sum(r["strict"] for r in rs), len(rs)),
            "amount_rel_err": mean_ci(rel),
        }

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["source"]].append(r)
        if r["source"] == "postflop":
            groups[r["street"]].append(r)
    out = {"all_micro": block(rows), **{k: block(v) for k, v in groups.items()}}
    if "preflop" in groups and "postflop" in groups:
        # the paper's "overall" is (close to) the mean of the pre-flop and post-flop scores
        out["overall_macro"] = {m: (out["preflop"][m]["value"] + out["postflop"][m]["value"]) / 2 for m in ("em", "aa")}
    conf: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        conf[r["action_class"]][r["pred_class"] or "unparsed"] += 1
    out["confusion"] = {k: dict(v) for k, v in conf.items()}
    return out


def _pct(ci: dict) -> str:
    if ci["value"] is None:
        return "-"
    return f"{100 * ci['value']:.1f}% [{100 * ci['lo']:.1f}, {100 * ci['hi']:.1f}]"


def report_md(name: str, meta: dict, summary: dict) -> str:
    lines = [f"# PokerBench: {name}", "", "```", json.dumps(meta, indent=2), "```", ""]
    if "overall_macro" in summary:
        om = summary["overall_macro"]
        lines += [f"**Overall (média pré/pós-flop, como no paper): EM {100 * om['em']:.2f}% | AA {100 * om['aa']:.2f}%**", ""]
    lines += ["| Recorte | n | EM | AA | Parse | Formato estrito | Erro rel. do valor (bet/raise) |",
              "|---|---|---|---|---|---|---|"]
    for key in ("all_micro", "preflop", "postflop", "flop", "turn", "river"):
        if key in summary:
            b = summary[key]
            rel = b["amount_rel_err"]["value"]
            lines.append(f"| {key} | {b['n']} | {_pct(b['em'])} | {_pct(b['aa'])} | {_pct(b['parsed'])} | "
                         f"{_pct(b['strict_format'])} | {'-' if rel is None else f'{100 * rel:.1f}%'} |")
    cols = CLASSES + ["unparsed"]
    lines += ["", "## Matriz de confusão (linhas = gabarito, colunas = previsto)", "",
              "| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for true_c in CLASSES:
        row = summary["confusion"].get(true_c, {})
        lines.append(f"| **{true_c}** | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    lines += ["", "## Referência do paper (arXiv 2501.08328, Tabela 2)", "",
              "| Modelo | EM | AA | EM pré-flop | EM pós-flop |", "|---|---|---|---|---|"]
    for model, ref in PAPER_REFERENCE.items():
        lines.append(f"| {model} | {ref['em']} | {ref['aa']} | {ref['pre_em']} | {ref['post_em']} |")
    lines += ["", "Notas: EM exige mesma ação e mesmo valor (comparação numérica, `raise 3` = `raise 3.0`). "
              "AA junta bet/raise/all-in numa classe só, como as 4 classes balanceadas do paper; a definição exata "
              "do paper pode diferir um pouco, então compare com cautela. 'all_micro' pesa cada item igual "
              "(o pós-flop domina); 'Overall' é a média simples pré/pós-flop.", ""]
    return "\n".join(lines)


def load_test_rows(sources: list[str], limit: int | None, seed: int) -> list[dict]:
    rows = []
    for s in sources:
        part = load_split(s, "test")
        if limit and limit < len(part):
            part = random.Random(f"{seed}:{s}").sample(part, limit)  # random subset keeps the class balance
        rows += part
    return rows


def run_eval(sampling_client, fmt, rows: list[dict], system_prompt: str | None = None, max_tokens: int = 16,
             temperature: float = 0.0, concurrency: int = 64, progress: bool = False) -> tuple[list[dict], dict]:
    prompts = [to_messages(r["instruction"], None, system_prompt) for r in rows]
    answers = sample_answers(sampling_client, fmt, prompts, max_tokens, temperature, concurrency, progress=progress)
    scored = []
    for r, a in zip(rows, answers):
        s = score(a["text"], r)
        scored.append({"id": r["id"], "source": r["source"], "street": r["street"], "label": r["label"],
                       "action_class": r["action_class"], "response": a["text"], "truncated": a["truncated"], **s})
    return scored, summarize(scored)


def evaluate_cli(args) -> Path:
    import tinker  # lazy

    from .chat import ChatFormat

    if not (args.model_path or args.base_model):
        raise SystemExit("--model-path (tinker://...) or --base-model is required")
    sources = ["preflop", "postflop"] if args.split == "both" else [args.split]
    rows = load_test_rows(sources, args.limit, args.seed)
    service = tinker.ServiceClient()
    sc = service.create_sampling_client(model_path=args.model_path, base_model=args.base_model).result()
    fmt = ChatFormat(sc.get_tokenizer(), thinking=args.thinking)
    print(f"evaluating {len(rows)} items ({', '.join(sources)}) ...", flush=True)
    scored, summary = run_eval(sc, fmt, rows, args.system_prompt, args.max_tokens, args.temperature,
                               args.concurrency, progress=True)
    name = args.name or time.strftime("%Y%m%d-%H%M%S")
    out = RESULTS_DIR / f"pokerbench-{name}"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"model": args.model_path or args.base_model, "split": args.split, "limit": args.limit,
            "seed": args.seed, "temperature": args.temperature, "max_tokens": args.max_tokens,
            "thinking": args.thinking, "system_prompt": args.system_prompt, "n": len(rows)}
    with open(out / "responses.jsonl", "w", encoding="utf-8") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2), encoding="utf-8")
    md = report_md(name, meta, summary)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nsaved to {out}")
    return out


def compare_cli(paths: list[Path]) -> str:
    lines = ["| Run | Modelo | n | Overall EM | Overall AA | EM pré | EM pós | AA pré | AA pós | Parse |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def v(s, k, m):
        return "{:.1f}".format(100 * s[k][m]["value"]) if k in s else "-"

    for p in paths:
        p = p / "summary.json" if p.is_dir() else p
        d = json.loads(p.read_text(encoding="utf-8"))
        s, meta = d["summary"], d["meta"]
        om = s.get("overall_macro")
        o_em, o_aa = ("{:.1f}".format(100 * om["em"]), "{:.1f}".format(100 * om["aa"])) if om else ("-", "-")
        cells = [p.parent.name, str(meta["model"]), str(meta["n"]), o_em, o_aa, v(s, "preflop", "em"),
                 v(s, "postflop", "em"), v(s, "preflop", "aa"), v(s, "postflop", "aa"), v(s, "all_micro", "parsed")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
