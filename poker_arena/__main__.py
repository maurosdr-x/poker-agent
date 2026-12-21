"""PokerLLMArena na linha de comando: python -m poker_arena serve | bot | demo"""

from __future__ import annotations

import argparse
import os
import random
import socket
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

from .bots import BOTS
from .client import ArenaClient, ArenaError, create_session, join_session, print_event, session_info, start_session
from .client import _request

DEMO_TABLE = [
    ("tight-1", "tight"),
    ("caller-1", "caller"),
    ("tight-2", "tight"),
    ("random-1", "random"),
    ("tight-3", "tight"),
    ("caller-2", "caller"),
]


def print_standings(standings: list[dict]) -> None:
    print(f"{'#':>2}  {'jogador':<16} {'lucro':>9} {'bb/100':>9}")
    for row in standings:
        print(f"{row['rank']:>2}  {row['name']:<16} {row['profit']:>+9} {row['bb_per_100']:>+9.1f}")


# ---------------------------------------------------------------- serve


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    app = create_app(db_path=args.db, decision_seconds=args.decision_seconds)
    print(f"Arena em http://{args.host}:{args.port}  (Ctrl+C para sair)", flush=True)
    # Long polls stay open for up to 30 s; do not let them hold the shutdown.
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=3)
    return 0


# ---------------------------------------------------------------- bot


def cmd_bot(args: argparse.Namespace) -> int:
    key = args.key or os.environ.get("ARENA_KEY")
    if not key:
        print("Falta a chave do jogador: use --key ou a variável de ambiente ARENA_KEY.", file=sys.stderr)
        return 2
    rng = random.Random()
    strategy = BOTS[args.bot]

    def on_event(event: dict) -> None:
        if event["type"] == "action":
            print(f"{event['decision_id']}: {event['message']}", flush=True)
        else:
            print_event(event)

    print(f"Bot '{args.bot}' conectando em {args.url} ...", flush=True)
    final = ArenaClient(args.url, key).play(lambda state: strategy(state, rng), on_event)
    print("Partida encerrada.")
    print_standings(final["standings"])
    return 0


# ---------------------------------------------------------------- demo


class _Server:
    """The real app on a real socket, in a background thread."""

    def __init__(self, db_path: str, port: int):
        import uvicorn

        from .server import create_app

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.bind(("127.0.0.1", port))
        self.url = f"http://127.0.0.1:{self._socket.getsockname()[1]}"
        config = uvicorn.Config(create_app(db_path=db_path), log_level="warning", timeout_graceful_shutdown=2)
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]}, daemon=True)

    def __enter__(self) -> "_Server":
        self._thread.start()
        deadline = time.monotonic() + 15
        while not self._server.started:
            if not self._thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("o servidor não subiu")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc) -> None:
        self._server.should_exit = True
        self._thread.join(10)
        self._socket.close()


def _all_hands(url: str, code: str) -> list[dict]:
    hands: list[dict] = []
    while True:
        after = hands[-1]["hand"] if hands else 0
        page = _request("GET", url, f"/api/sessions/{code}/hands?after={after}&limit=20")["hands"]
        if not page:
            return hands
        hands += page


def run_demo(hands: int, port: int = 0, seed: int | None = None) -> dict:
    """Play one match over HTTP. Returns the facts, with "problems" listing everything that is wrong."""
    events: Counter = Counter()
    problems: list[str] = []
    lock = threading.Lock()

    def on_event(event: dict) -> None:
        with lock:
            events[event["type"]] += 1
        print_event(event)

    def run_bot(url: str, key: str, name: str, strategy, rng: random.Random) -> None:
        try:
            ArenaClient(url, key, retry_seconds=10).play(lambda state: strategy(state, rng), on_event)
        except Exception as e:  # a dead thread must fail the demo, not disappear
            with lock:
                problems.append(f"{name} parou: {type(e).__name__}: {e}")

    with tempfile.TemporaryDirectory(prefix="arena-demo-", ignore_cleanup_errors=True) as folder:
        with _Server(str(Path(folder) / "demo.db"), port) as server:
            url = server.url
            host = create_session(url, DEMO_TABLE[0][0], hands)
            code = host["session_code"]
            print(f"Sessão {code} em {url}: {hands} mãos, 6 bots por HTTP", flush=True)
            seats = [host] + [join_session(url, code, name) for name, _ in DEMO_TABLE[1:]]
            threads = [
                threading.Thread(
                    target=run_bot,
                    args=(url, seat["player_key"], name, BOTS[bot], random.Random(None if seed is None else seed + i)),
                    daemon=True,
                )
                for i, ((name, bot), seat) in enumerate(zip(DEMO_TABLE, seats))
            ]
            started = time.monotonic()
            for t in threads:
                t.start()
            start_session(url, code, host["player_key"])
            for t in threads:
                t.join()
            seconds = time.monotonic() - started
            session = session_info(url, code)
            played = _all_hands(url, code)

    profits = {p["name"]: p["profit"] for p in session["players"]}
    timeouts = sum(p["timeouts"] for p in session["players"])
    decisions = sum(1 for h in played for e in h["history"] if not e["action"].startswith("post_"))
    if session["status"] != "finished":
        problems.append(f"sessão terminou com status {session['status']}")
    if sum(profits.values()) != 0:
        problems.append(f"lucros somam {sum(profits.values())}, deveriam somar 0")
    if any(sum(h["net"]) != 0 for h in played):
        problems.append("há mãos cujo resultado não soma 0")
    if [h["hand"] for h in played] != list(range(1, hands + 1)) or session["hands_played"] != hands:
        problems.append(f"mãos gravadas: {len(played)}, jogadas: {session['hands_played']}, esperadas: {hands}")
    if timeouts:
        problems.append(f"{timeouts} timeouts")
    if events["action"] != decisions:
        problems.append(f"bots enviaram {events['action']} ações, o histórico tem {decisions}")
    for kind in ("decide_error", "illegal_action", "stale_decision"):
        if events[kind]:
            problems.append(f"{events[kind]} eventos {kind}")
    return {
        "standings": session["standings"],
        "profits": profits,
        "hands": len(played),
        "seconds": seconds,
        "decisions": decisions,
        "timeouts": timeouts,
        "problems": problems,
    }


def cmd_demo(args: argparse.Namespace) -> int:
    facts = run_demo(args.hands, args.port)
    print_standings(facts["standings"])
    print(
        f"{facts['hands']} mãos em {facts['seconds']:.1f} s, {facts['decisions']} decisões, "
        f"{facts['timeouts']} timeouts, soma dos lucros {sum(facts['profits'].values())}"
    )
    for problem in facts["problems"]:
        print(f"ERRO: {problem}", file=sys.stderr)
    if facts["problems"]:
        return 1
    print("Tudo certo.")
    return 0


# ---------------------------------------------------------------- entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m poker_arena", description="Arena de poker 6-max para agentes LLM")
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="sobe o servidor e a página")
    serve.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 para aceitar outras máquinas")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--db", default="arena.db", help="arquivo SQLite")
    serve.add_argument("--decision-seconds", type=float, default=10.0, help="tempo por decisão")
    serve.set_defaults(run=cmd_serve)

    bot = commands.add_parser("bot", help="conecta um bot pronto a uma sessão")
    bot.add_argument("--url", default="http://127.0.0.1:8000", help="endereço da arena")
    bot.add_argument("--key", help="chave do jogador (pk_...); melhor usar a variável ARENA_KEY")
    bot.add_argument("--bot", choices=sorted(BOTS), default="tight")
    bot.set_defaults(run=cmd_bot)

    demo = commands.add_parser("demo", help="partida completa de 6 bots por HTTP, com verificação")
    demo.add_argument("--hands", type=int, default=100, help="número de mãos (1 a 1000)")
    demo.add_argument("--port", type=int, default=0, help="0 escolhe uma porta livre")
    demo.set_defaults(run=cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except ArenaError as e:
        print(f"Erro da arena: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrompido.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
