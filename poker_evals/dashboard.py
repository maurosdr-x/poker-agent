"""Build a self-contained HTML dashboard from results/ (evals), runs/ (training logs) and eval_criteria.json.

    python -m poker_evals dashboard            -> results/dashboard.html
Every `run` also regenerates it, so the page is always current after an eval.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from .runner import DATA_DIR, RESULTS_DIR, ROOT, read_jsonl
from .tasks import GAME, TASKS, tasks_for

RUNS_DIR = ROOT / "runs"
CRITERIA_FILE = ROOT / "eval_criteria.json"
TEMPLATE = Path(__file__).with_name("dashboard_template.html")

_STEP_RE = re.compile(r"(?:^|[-_])(?:step|ckpt|checkpoint)[-_]?(\d+)", re.IGNORECASE)
MAX_FAILURES = 15
MAX_TRAIN_POINTS = 800


def _infer_step_group(name: str, summary: dict) -> tuple[int | None, str]:
    step, group = summary.get("step"), summary.get("group")
    m = _STEP_RE.search(name)
    if step is None and m:
        step = int(m.group(1))
    if not group:
        group = (name[: m.start()] + name[m.end():]).strip("-_") if m else name
    return step, group or name


def _gold_text(task: str, item: dict) -> str:
    if task.startswith("legality"):
        lg = item["situation"]["legal"]
        acts = [k if not isinstance(v, list) else f"{k} {v[0]:g}–{v[1]:g}"
                for k, v in lg.items() if v not in (None, False)]
        return "ações legais: " + ", ".join(acts)
    if "best" in item:
        evs = ", ".join(f"{k} {v:+.3f}" for k, v in item["ev"].items())
        return f"melhor: {item['best']}  (EV em bb: {evs})"
    if task == "hand_category":
        return item["gold_name"]
    return str(item.get("gold"))


def _is_failure(task, score: dict) -> bool:
    if "ev_loss" in score:
        return score["ev_loss"] > 1e-9
    if "correct" in score:
        return not score["correct"]
    return not score.get("valid", True)


def _failures(run_dir: Path, data_dir: Path) -> dict[str, list]:
    path = run_dir / "responses.jsonl"
    if not path.exists():
        return {}
    gold_cache: dict[str, dict] = {}
    by_task: dict[str, list] = {}
    for r in read_jsonl(path):
        if _is_failure(r["task"], r["score"]):
            by_task.setdefault(r["task"], []).append(r)
    out = {}
    for task, rows in by_task.items():
        if task not in gold_cache:
            p = data_dir / f"{task}.jsonl"
            gold_cache[task] = {it["id"]: it for it in read_jsonl(p)} if p.exists() else {}
        rows.sort(key=lambda r: -r["score"].get("ev_loss", 0))  # costliest decisions first
        out[task] = [{
            "id": r["id"],
            "gold": _gold_text(task, gold_cache[task][r["id"]]) if r["id"] in gold_cache[task] else "",
            "score": {k: v for k, v in r["score"].items() if not isinstance(v, (dict, list))},
            "truncated": r.get("truncated"),
            "error": r.get("error"),
            "response": (r["response"] or "")[-1500:],
            "prompt": r["prompt"][:2500],
        } for r in rows[:MAX_FAILURES]]
    return out


def _pokerbench_classes(run_dir: Path) -> dict[str, list[int]]:
    """Hits and totals per street group and correct action. The average hides actions the model never takes."""
    path = run_dir / "responses.jsonl"
    out: dict[str, list[int]] = {}
    for r in read_jsonl(path) if path.exists() else []:
        cell = out.setdefault(f"{r['source']}/{r['action_class']}", [0, 0])
        cell[0] += r["pred_class"] == r["action_class"]
        cell[1] += 1
    return out


def _downsample(rows: list[dict], n: int) -> list[dict]:
    if len(rows) <= n:
        return rows
    stride = len(rows) / n
    return [rows[int(i * stride)] for i in range(n)] + [rows[-1]]


def collect(results_dir: Path = RESULTS_DIR, data_dir: Path = DATA_DIR, runs_dir: Path = RUNS_DIR) -> dict:
    evals, pokerbench = [], []
    for sp in sorted(results_dir.glob("*/summary.json")):
        try:
            s = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = sp.parent.name
        if "tasks" in s and "agent" in s:  # poker_evals run
            step, group = _infer_step_group(name, s)
            agent = s["agent"]
            evals.append({
                "run": name, "created": s.get("created"), "agent": agent,
                "model": agent.get("model") or agent.get("agent"),
                "reference": agent.get("agent") in ("random", "oracle"),
                "step": step, "group": group, "datasets": s.get("datasets", {}),
                "limit": s.get("limit"), "tasks": s["tasks"],
                "failures": _failures(sp.parent, data_dir),
            })
        elif "summary" in s and "meta" in s:  # poker_train PokerBench eval
            summ = s["summary"]
            pokerbench.append({
                "run": name, "meta": s["meta"],
                "all_micro": summ.get("all_micro", {}),
                "overall_macro": summ.get("overall_macro"),
                "classes": _pokerbench_classes(sp.parent),
            })
    evals.sort(key=lambda e: e["created"] or "")

    training = []
    if runs_dir.exists():
        for rd in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            def rows(fname):
                p = rd / fname
                return read_jsonl(p) if p.exists() else []
            metrics, val, ckpts = rows("metrics.jsonl"), rows("val.jsonl"), rows("checkpoints.jsonl")
            if metrics or val:
                training.append({"name": rd.name, "metrics": _downsample(metrics, MAX_TRAIN_POINTS),
                                 "val": val, "checkpoints": ckpts,
                                 "updated": datetime.fromtimestamp(rd.stat().st_mtime).isoformat(timespec="seconds")})

    manifest = data_dir / "manifest.json"
    criteria = {}
    if CRITERIA_FILE.exists():
        criteria = {k: v for k, v in json.loads(CRITERIA_FILE.read_text(encoding="utf-8")).items()
                    if not k.startswith("_")}
    return {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "tasks": [{"name": t.name, "level": t.level, "description": t.description,
                   "main_metric": t.main_metric, "higher_is_better": t.higher_is_better}
                  for t in (TASKS[n] for n in tasks_for(GAME))],  # other games stay in each run's report.md
        "evals": evals,
        "pokerbench": pokerbench,
        "training": training,
        "criteria": criteria,
        "manifest": json.loads(manifest.read_text()) if manifest.exists() else {},
    }


def build_dashboard(out: Path | None = None, **kw) -> Path:
    out = out or (RESULTS_DIR / "dashboard.html")
    data = collect(**kw)
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
