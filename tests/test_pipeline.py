"""End-to-end: build tiny datasets, run the HTTP agent against a fake OpenAI-compatible server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

from poker_evals.agents import make_agent
from poker_evals.runner import build, compare, run
from poker_evals.tasks import TASKS


class FakeLLM(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        answer = "Let me think.\nANSWER: fold" if "Legal actions" in prompt else "ANSWER: A"
        out = json.dumps({"choices": [{"message": {"role": "assistant", "content": answer}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_end_to_end(tmp_path):
    data, results = tmp_path / "data", tmp_path / "results"
    names = ["legality", "hand_compare", "river_call"]
    build(1, data, names, {n: 6 for n in names}, force=False)

    srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        args = SimpleNamespace(agent="openai", model="fake", base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                               temperature=0.0, max_tokens=64, seed=0)
        out = run(make_agent(args), names, data, results, limit=None, samples=1, workers=2, run_name="fake")
    finally:
        srv.shutdown()

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert set(summary["tasks"]) == set(names)
    assert summary["tasks"]["river_call"]["metrics"]["valid"]["value"] == 1.0  # "fold" is legal there
    assert summary["tasks"]["hand_compare"]["metrics"]["parsed"]["value"] == 1.0
    assert all(t["errors"] == 0 for t in summary["tasks"].values())
    assert "river_call" in compare([out / "summary.json"], None)

    # dashboard: embeds the run, its failures and a training log
    from poker_evals.dashboard import build_dashboard
    rd = tmp_path / "runs" / "exp1"
    rd.mkdir(parents=True)
    (rd / "metrics.jsonl").write_text('{"step": 1, "lr": 0.001, "train_nll": 1.5}\n')
    html = build_dashboard(tmp_path / "d.html", results_dir=results, data_dir=data,
                           runs_dir=tmp_path / "runs").read_text(encoding="utf-8")
    assert '"run": "fake"' in html and '"exp1"' in html and "/*__DATA__*/" not in html


def test_oracle_is_perfect(tmp_path, monkeypatch):
    data, results = tmp_path / "data", tmp_path / "results"
    names = list(TASKS)
    for n in ("pushfold", "pushfold_6max"):
        monkeypatch.setattr(TASKS[n], "MC_SAMPLES", 2000)  # keep the test fast
    build(3, data, names, {n: 10 for n in names}, force=False)
    o = run(make_agent(SimpleNamespace(agent="oracle", seed=0)), names, data, results, None, 1, 1, "o")
    s = json.loads((o / "summary.json").read_text(encoding="utf-8"))
    for name, t in s["tasks"].items():
        v = t["metrics"][t["main_metric"]]["value"]
        assert v == (1.0 if t["higher_is_better"] else 0.0), name
