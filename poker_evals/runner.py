"""Build datasets, run an agent over them, write the report card, compare runs."""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import __version__
from .stats import mean, rate
from .tasks import TASKS

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------------- io

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# --------------------------------------------------------------------------- build

def build(seed: int, data_dir: Path, task_names: list[str], counts: dict[str, int], force: bool) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"tasks": {}}
    for name in task_names:
        task = TASKS[name]
        path = data_dir / f"{name}.jsonl"
        if path.exists() and not force:
            print(f"[skip] {path.name} already exists (eval sets must stay fixed; use --force to rebuild)")
            continue
        n = counts.get(name, task.default_n)
        t0 = time.perf_counter()
        items = task.finalize(task.build(random.Random(f"{seed}:{name}"), n))
        write_jsonl(path, items)
        manifest["tasks"][name] = {"n": len(items), "seed": seed, "sha": file_sha(path), "level": task.level}
        print(f"[built] {path.name}: {len(items)} items in {time.perf_counter() - t0:.1f}s")
    manifest["version"] = __version__
    manifest_path.write_text(json.dumps(manifest, indent=2))


# --------------------------------------------------------------------------- metrics

def answered(row: dict) -> bool:
    """Did the model really give a usable answer? A response cut off before its ANSWER: line does not
    count, even if the lenient parser found a number or an action word in the last line."""
    s = row["score"]
    ok = s["valid"] if "ev_loss" in s else s["parsed"]
    return bool(ok and (s["strict_format"] or not row.get("truncated")))


def task_metrics(task, rows: list[dict]) -> dict:
    """The task's metrics plus the same quality measured only on answered items, so that
    'did not answer' and 'played badly' can be told apart."""
    metrics = task.aggregate([r["score"] for r in rows])
    good = [r["score"] for r in rows if answered(r)]
    metrics["answered"] = rate([{"x": answered(r)} for r in rows], "x")
    if "ev_loss" in task.main_metric:
        metrics[f"{task.main_metric}_answered"] = mean(good, task.main_metric)
        metrics["accuracy_answered"] = rate(good, "correct")
    else:
        key = "valid" if task.main_metric == "valid" else "correct"
        metrics[f"{task.main_metric}_answered"] = rate(good, key)
    return metrics


def rescore(run_dir: Path) -> bool:
    """Recompute the metrics of a finished run from its saved responses (no model calls)."""
    sp, rp = run_dir / "summary.json", run_dir / "responses.jsonl"
    if not (sp.exists() and rp.exists()):
        return False
    summary = json.loads(sp.read_text(encoding="utf-8"))
    if "tasks" not in summary or "agent" not in summary:
        return False  # not a poker_evals run
    by_task: dict[str, list] = {}
    for r in read_jsonl(rp):
        by_task.setdefault(r["task"], []).append(r)
    for name, t in summary["tasks"].items():
        if name in TASKS and name in by_task:
            t["metrics"] = task_metrics(TASKS[name], by_task[name])
    sp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "report.md").write_text(report_md(summary), encoding="utf-8")
    return True


# --------------------------------------------------------------------------- run

def run(agent, task_names: list[str], data_dir: Path, out_dir: Path, limit: int | None,
        samples: int, workers: int, run_name: str | None, step: int | None = None,
        group: str | None = None, append: bool = False) -> Path:
    run_name = run_name or f"{datetime.now():%Y%m%d-%H%M%S}-{_slug(agent.describe())}"
    out = out_dir / run_name
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "run": run_name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "agent": agent.describe(),
        "samples": samples,
        "limit": limit,
        "step": step,
        "group": group,
        "datasets": {},
        "tasks": {},
    }
    all_rows = []
    if append and (out / "summary.json").exists():
        old = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        for k in ("agent", "samples", "limit"):
            if old[k] != summary[k]:
                raise SystemExit(f"--append: o run existente usou outro {k}: {old[k]} != {summary[k]}")
        summary.update({k: old.get(k) for k in ("created", "step", "group")})
        summary["datasets"] = {k: v for k, v in old["datasets"].items() if k not in task_names}
        summary["tasks"] = {k: v for k, v in old["tasks"].items() if k not in task_names}
        all_rows = [r for r in read_jsonl(out / "responses.jsonl") if r["task"] not in task_names]
    for name in task_names:
        task = TASKS[name]
        path = data_dir / f"{name}.jsonl"
        if not path.exists():
            print(f"[missing] {path} - run `python -m poker_evals build` first")
            continue
        items = read_jsonl(path)[: limit or None]
        summary["datasets"][name] = file_sha(path)
        jobs = [(it, s) for it in items for s in range(samples)]

        def work(job, task=task):
            item, s = job
            prompt = task.prompt(item)
            t0 = time.perf_counter()
            err, meta = None, {}
            try:
                resp = agent.respond(task, item, prompt)
                if isinstance(resp, tuple):
                    resp, meta = resp
            except Exception as e:  # a failed request counts as an unreadable answer
                resp, err = "", f"{type(e).__name__}: {e}"
            return {
                "task": name, "id": item["id"], "sample": s, "prompt": prompt, "response": resp,
                "error": err, "latency_s": round(time.perf_counter() - t0, 3),
                "truncated": meta.get("truncated"), "tokens": meta.get("tokens"),
                "score": task.score(item, resp),
            }

        t0 = time.perf_counter()
        if workers > 1 and agent.parallel_safe:
            with ThreadPoolExecutor(workers) as pool:
                rows = list(pool.map(work, jobs))
        else:
            rows = [work(j) for j in jobs]
        metrics = task_metrics(task, rows)
        errors = sum(1 for r in rows if r["error"])
        trunc = [r["truncated"] for r in rows if r["truncated"] is not None]
        truncated_rate = sum(trunc) / len(trunc) if trunc else None
        toks = [r["tokens"] for r in rows if r.get("tokens") is not None]
        summary["tasks"][name] = {
            "level": task.level,
            "description": task.description,
            "main_metric": task.main_metric,
            "higher_is_better": task.higher_is_better,
            "metrics": metrics,
            "errors": errors,
            "truncated_rate": truncated_rate,
            "mean_output_tokens": sum(toks) / len(toks) if toks else None,
        }
        main = metrics[task.main_metric]
        extra = f", errors={errors}" if errors else ""
        extra += f", truncated={100 * truncated_rate:.0f}%" if truncated_rate else ""
        if metrics["answered"]["value"] < 1:
            k = f"{task.main_metric}_answered"
            extra += f", respondeu={_short('answered', metrics['answered'])}, nessas={_short(k, metrics[k])}"
        print(f"[{name}] {task.main_metric} = {fmt_metric(task.main_metric, main)}"
              f"  (n={len(rows)}, {time.perf_counter() - t0:.1f}s{extra})")
        all_rows.extend(rows)

    write_jsonl(out / "responses.jsonl", all_rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(report_md(summary), encoding="utf-8")
    print(f"\nReport: {out / 'report.md'}")
    if out_dir.resolve() == RESULTS_DIR.resolve():
        try:
            from .dashboard import build_dashboard
            print(f"Painel: {build_dashboard()}")
        except Exception as e:  # the dashboard must never break an eval run
            print(f"[aviso] painel não atualizado: {e}")
    return out


def _slug(desc: dict) -> str:
    s = desc.get("model") or desc["agent"]
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in s.split("/")[-1])[:40]


# --------------------------------------------------------------------------- reporting

def _is_rate(metric_name: str) -> bool:
    return not any(k in metric_name for k in ("ev_loss", "mae"))


def fmt_metric(name: str, m: dict) -> str:
    if m.get("value") is None:
        return "-"
    if _is_rate(name):
        return f"{100 * m['value']:.1f}% [{100 * m['lo']:.1f}, {100 * m['hi']:.1f}]"
    return f"{m['value']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]"


def _short(name: str, m: dict) -> str:
    if m.get("value") is None:
        return "-"
    return f"{100 * m['value']:.1f}%" if _is_rate(name) else f"{m['value']:.3f}"


def report_md(summary: dict) -> str:
    lines = [
        f"# Boletim de evals: {summary['run']}",
        "",
        f"- Agente: `{json.dumps(summary['agent'], ensure_ascii=False)}`",
        f"- Data: {summary['created']}  |  amostras por item: {summary['samples']}"
        + (f"  |  limit: {summary['limit']}" if summary.get("limit") else ""),
        "",
        "Intervalos entre colchetes = IC 95%. `ev_loss` e `mae` -> menor é melhor; o resto -> maior é melhor.",
        "`answered` = deu resposta utilizável (não cortada). `*_answered` = a nota só nesses itens: separa "
        "\"não respondeu\" de \"jogou mal\".",
        "",
    ]
    by_level: dict[int, list] = {}
    for name, t in summary["tasks"].items():
        by_level.setdefault(t["level"], []).append((name, t))
    titles = {0: "Nível 0: formato e legalidade", 1: "Nível 1: conhecimento", 2: "Nível 2: decisão (perda de EV)"}
    for lvl in sorted(by_level):
        lines += [f"## {titles.get(lvl, f'Nível {lvl}')}", "",
                  "| Eval | Métrica principal | Valor [IC 95%] | n | Outras métricas |", "|---|---|---|---|---|"]
        for name, t in by_level[lvl]:
            main = t["metrics"][t["main_metric"]]
            others = ", ".join(
                f"{k}={_short(k, v)}" for k, v in t["metrics"].items()
                if k != t["main_metric"] and not k.startswith("acc[")
            )
            if t.get("errors"):
                others += f", **erros de requisição={t['errors']}**"
            if t.get("truncated_rate"):
                others += f", **truncadas={100 * t['truncated_rate']:.0f}%**"
            if t.get("mean_output_tokens"):
                others += f", tokens/resp={t['mean_output_tokens']:.0f}"
            lines.append(f"| {name} | {t['main_metric']} | {fmt_metric(t['main_metric'], main)} | "
                         f"{main.get('n', 0)} | {others} |")
        lines.append("")
        for name, t in by_level[lvl]:
            per_cat = {k: v for k, v in t["metrics"].items() if k.startswith("acc[")}
            if per_cat:
                lines.append(f"**{name} por categoria:** " + ", ".join(
                    f"{k[4:-1]}={_short(k, v)}" for k, v in per_cat.items()))
                lines.append("")
    return "\n".join(lines)


def _common_items(summary_paths: list[Path], runs: list[dict], tasks: list[str]) -> list[str]:
    """Quality on the items that every run answered: the fair way to see if the play itself improved."""
    rows = []
    for p in summary_paths:
        rp = p.parent / "responses.jsonl"
        if not rp.exists():
            return []
        by: dict[str, dict] = {}
        for r in read_jsonl(rp):
            if answered(r):
                by.setdefault(r["task"], {})[(r["id"], r["sample"])] = r["score"]
        rows.append(by)
    lines = ["", "## Só nos itens que todos os runs responderam", "",
             "Aqui a diferença é de qualidade da decisão, não de formato ou de resposta cortada.", "",
             "| Eval | Métrica | itens | " + " | ".join(r["run"] for r in runs) + " |",
             "|---|---|---|" + "---|" * len(runs)]
    n_rows = 0
    for name in tasks:
        shas = {r.get("datasets", {}).get(name) for r in runs}
        if name not in TASKS or len(shas) != 1 or None in shas:
            continue  # some run lacks this eval, or used a different dataset
        task = TASKS[name]
        common = sorted(set.intersection(*[set(by.get(name, {})) for by in rows]))
        metric = task.main_metric
        agg = mean if "ev_loss" in metric else rate
        key = metric if "ev_loss" in metric else "valid" if metric == "valid" else "correct"
        cells = [fmt_metric(metric, agg([by[name][k] for k in common], key)) if common else "-" for by in rows]
        lines.append(f"| {name} | {metric} {'↑' if task.higher_is_better else '↓'} | {len(common)} | "
                     + " | ".join(cells) + " |")
        n_rows += 1
    return lines if n_rows else []


def compare(summary_paths: list[Path], out: Path | None) -> str:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in summary_paths]
    tasks: list[str] = []
    for r in runs:
        for name in r["tasks"]:
            if name not in tasks:
                tasks.append(name)
    tasks.sort(key=lambda n: (TASKS[n].level if n in TASKS else 9, list(TASKS).index(n) if n in TASKS else 0))
    head = "| Eval | Métrica | " + " | ".join(r["run"] for r in runs) + " |"
    lines = ["# Comparação de runs", "", head, "|---|---|" + "---|" * len(runs)]
    for name in tasks:
        t0 = next(r["tasks"][name] for r in runs if name in r["tasks"])
        metric = t0["main_metric"]
        arrow = "↑" if t0["higher_is_better"] else "↓"
        cells = []
        for r in runs:
            t = r["tasks"].get(name)
            cells.append(fmt_metric(metric, t["metrics"][metric]) if t else "-")
        lines.append(f"| {name} | {metric} {arrow} | " + " | ".join(cells) + " |")
    shas = {json.dumps(r.get("datasets", {}), sort_keys=True) for r in runs}
    if len(shas) > 1:
        lines += ["", "> ⚠️ Os runs não usaram exatamente os mesmos datasets (ou o mesmo `--limit`); "
                      "a comparação pode não ser justa."]
    lines += _common_items(summary_paths, runs, tasks)
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text, encoding="utf-8")
    return text
