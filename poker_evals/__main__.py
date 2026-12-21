"""CLI:  python -m poker_evals {build,run,compare,show} ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .agents import make_agent
from .runner import DATA_DIR, RESULTS_DIR, build, compare, read_jsonl, rescore, run
from .tasks import GAME, TASKS, tasks_for


def _task_list(spec: str | None) -> list[str]:
    if not spec:
        return tasks_for(GAME)
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok == "all":
            out += list(TASKS)
        elif tok in ("6max", "hu"):
            out += tasks_for(tok)
        elif tok.startswith("level"):
            lvl = int(tok[5:])
            out += [n for n in tasks_for(GAME) if TASKS[n].level == lvl]
        elif tok in TASKS:
            out.append(tok)
        else:
            raise SystemExit(f"unknown task {tok!r}; choose from {', '.join(TASKS)} or 6max, hu, all, level0/level1/level2")
    return list(dict.fromkeys(out))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    p = argparse.ArgumentParser(prog="poker_evals", description="Evals for a poker-playing agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="generate the fixed eval datasets")
    b.add_argument("--seed", type=int, default=20261215)
    b.add_argument("--tasks", default="6max")
    b.add_argument("--n", type=int, default=None, help="items per task (default: each task's default)")
    b.add_argument("--data-dir", type=Path, default=DATA_DIR)
    b.add_argument("--force", action="store_true", help="overwrite existing datasets")

    r = sub.add_parser("run", help="run an agent over the datasets")
    r.add_argument("--agent", required=True, choices=["random", "oracle", "openai", "ollama", "hf", "tinker"])
    r.add_argument("--model", help="model name (openai/ollama/tinker base model) or path/HF id (hf)")
    r.add_argument("--model-path", help="tinker: your checkpoint, e.g. tinker://<run-id>/sampler_weights/<name>")
    r.add_argument("--thinking", action="store_true", help="tinker: enable the chat template's thinking mode")
    r.add_argument("--base-url", help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1")
    r.add_argument("--tasks", default="6max", help="6max (default) | hu | all | level0,level1 | task names")
    r.add_argument("--append", action="store_true",
                   help="add the tasks to an existing run of the same --name, keeping its other tasks")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--samples", type=int, default=1, help="answers per item (use >1 with temperature > 0)")
    r.add_argument("--limit", type=int, default=None, help="only the first N items of each task (smoke test)")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--name", help="run name (default: timestamp + model)")
    r.add_argument("--step", type=int, help="training step of this checkpoint (for the dashboard's curves)")
    r.add_argument("--group", help="experiment name this checkpoint belongs to (default: inferred from --name)")
    r.add_argument("--data-dir", type=Path, default=DATA_DIR)
    r.add_argument("--out-dir", type=Path, default=RESULTS_DIR)

    c = sub.add_parser("compare", help="compare the main metric across runs")
    c.add_argument("runs", nargs="+", type=Path, help="run folders or summary.json files")
    c.add_argument("--out", type=Path)

    d = sub.add_parser("dashboard", help="build results/dashboard.html from results/ and runs/")
    d.add_argument("--out", type=Path, default=RESULTS_DIR / "dashboard.html")

    e = sub.add_parser("rescore", help="recompute metrics from saved responses (no model calls)")
    e.add_argument("runs", nargs="*", type=Path, help="run folders (default: all in results/)")

    s = sub.add_parser("show", help="print a few prompts of a task (to see what the model sees)")
    s.add_argument("task", choices=list(TASKS))
    s.add_argument("-k", type=int, default=1)
    s.add_argument("--data-dir", type=Path, default=DATA_DIR)

    a = p.parse_args(argv)
    if a.cmd == "build":
        names = _task_list(a.tasks)
        build(a.seed, a.data_dir, names, {n: a.n for n in names} if a.n else {}, a.force)
    elif a.cmd == "run":
        run(make_agent(a), _task_list(a.tasks), a.data_dir, a.out_dir, a.limit, a.samples, a.workers, a.name,
            step=a.step, group=a.group, append=a.append)
    elif a.cmd == "compare":
        paths = [x / "summary.json" if x.is_dir() else x for x in a.runs]
        print(compare(paths, a.out))
    elif a.cmd == "dashboard":
        from .dashboard import build_dashboard
        print(f"Painel: {build_dashboard(a.out)}")
    elif a.cmd == "rescore":
        from .dashboard import build_dashboard
        for d in a.runs or sorted(x for x in RESULTS_DIR.iterdir() if x.is_dir()):
            if rescore(d):
                print(f"[rescore] {d.name}")
        print(f"Painel: {build_dashboard()}")
    elif a.cmd == "show":
        task = TASKS[a.task]
        for item in read_jsonl(a.data_dir / f"{a.task}.jsonl")[: a.k]:
            print(f"----- {item['id']} -----\n{task.prompt(item)}\n")


if __name__ == "__main__":
    main()
