"""Joga na PokerLLMArena com o modelo treinado: python -m arena_agent --create 100 | --join CODIGO | --key pk_...

Fala com a arena só por HTTP (poker_arena/client.py), como qualquer jogador de fora. O modelo roda no Tinker.
Com --mcp, joga pelo MCP da arena, e o modelo decide chamando a ferramenta act (ver mcp_mode.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from poker_arena.client import ArenaClient, ArenaError, _request, create_session, join_session, print_event
from poker_arena.client import session_info, start_session

from .translate import KNOWN, make_prompt, situation, to_action

ROOT = Path(__file__).resolve().parent.parent
MARGIN = 1.5  # segundos guardados para a resposta chegar à arena antes do fim do relógio


def latest_weights(run: str) -> str:
    """Endereço dos pesos de jogo mais recentes do treino `run`."""
    path = ROOT / "runs" / run / "checkpoints.jsonl"
    if not path.exists():
        raise SystemExit(f"Não achei {path}. Use --model-path tinker://.../sampler_weights/...")
    found = [r["sampler_path"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
             if r.get("sampler_path")]
    if not found:
        raise SystemExit(f"{path} não tem pesos de jogo (sampler_path).")
    return found[-1]


class TinkerModel:
    """Pergunta -> texto da resposta, com o mesmo formato de chat do treino."""

    def __init__(self, model_path: str):
        import tinker  # só aqui: o resto funciona sem o Tinker instalado
        from tinker import types

        from poker_train.chat import ChatFormat

        self._types = types
        self._client = tinker.ServiceClient().create_sampling_client(model_path=model_path)
        self._format = ChatFormat(self._client.get_tokenizer())
        self._params = types.SamplingParams(max_tokens=16, temperature=0.0, stop=[self._format.end_token_id])
        self.tokens_in = self.tokens_out = 0

    def __call__(self, prompt: str, timeout: float) -> str:
        ids = self._format.prompt_ids([{"role": "user", "content": prompt}])
        self.tokens_in += len(ids)
        future = self._client.sample(prompt=self._types.ModelInput.from_ints(ids), num_samples=1,
                                     sampling_params=self._params)
        tokens = future.result(timeout=timeout).sequences[0].tokens
        self.tokens_out += len(tokens)
        return self._format.tok.decode(tokens, skip_special_tokens=True).strip()


class Player:
    """A função decide(state) do ArenaClient, guardando cada decisão."""

    def __init__(self, model, log=None):
        self.model, self.log, self.decisions = model, log, []

    def __call__(self, state: dict):
        started = time.monotonic()
        prompt, answer, problem = make_prompt(state), None, None
        try:
            answer = self.model(prompt, max(0.5, state["seconds_left"] - MARGIN))
        except Exception as e:  # sem resposta a tempo: check ou fold, e a partida continua
            problem = f"modelo sem resposta: {type(e).__name__}: {e}"
        action, amount, adjusted = to_action(answer, state)
        row = {"decision_id": state["decision_id"], "hand": state["hand"], "street": state["street"],
               "position": state["hero"]["position"], "cards": state["hero"]["cards"], "board": state["board"],
               "pot": state["pot"], "to_call": state["to_call"], "legal": state["legal"],
               "situation": situation(state), "answer": answer, "action": action, "amount": amount,
               "adjusted": problem or adjusted, "failed": problem is not None,
               "seconds": round(time.monotonic() - started, 2), "prompt": prompt}
        self.decisions.append(row)
        if self.log:
            self.log.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.log.flush()
        return action, amount


# ---------------------------------------------------------------- resumo


def summarize(decisions: list[dict], hands: list[dict], seat: int) -> dict:
    """Lucro em bb, com a margem de erro, e o que o modelo fez em cada tipo de situação."""
    from poker_evals.stats import mean_ci

    net = {h["hand"]: h["net"][seat] / 100 for h in hands}
    ci = mean_ci(list(net.values()))
    by_situation: dict[str, dict] = {}
    groups = defaultdict(list)
    for d in decisions:
        groups[d["situation"]].append(d)
    for name, rows in sorted(groups.items(), key=lambda g: -len(g[1])):
        played = {d["hand"] for d in rows} & net.keys()
        by_situation[name] = {"decisions": len(rows), "actions": dict(Counter(d["action"] for d in rows)),
                              "hands": len(played), "net_bb": round(sum(net[h] for h in played), 1)}
    voluntary, raised = set(), set()
    for h in hands:
        for e in h["history"]:
            if e["seat"] == seat and e["street"] == "preflop" and e["action"] in ("call", "raise"):
                voluntary.add(h["hand"])
                if e["action"] == "raise":
                    raised.add(h["hand"])
    n, seconds = max(1, len(hands)), sorted(d["seconds"] for d in decisions) or [0.0]
    return {
        "hands": len(hands), "net_bb": round(sum(net.values()), 1),
        "bb_per_100": {k: None if ci[k] is None else round(100 * ci[k], 1) for k in ("value", "lo", "hi")},
        "vpip": round(len(voluntary) / n, 3), "pfr": round(len(raised) / n, 3),
        "decisions": len(decisions), "failed": sum(d["failed"] for d in decisions),
        "adjusted": sum(bool(d["adjusted"]) and not d["failed"] for d in decisions),
        "unfamiliar": sum(d["situation"] != KNOWN for d in decisions),
        "seconds_median": seconds[len(seconds) // 2], "seconds_max": seconds[-1],
        "by_situation": by_situation,
    }


def print_summary(s: dict, standings: list[dict]) -> None:
    print(f"\n{'#':>2}  {'jogador':<16} {'bb/100':>9}")
    for row in standings:
        print(f"{row['rank']:>2}  {row['name']:<16} {row['bb_per_100']:>+9.1f}")
    ci = s["bb_per_100"]
    print(f"\n{s['hands']} mãos: {s['net_bb']:+.1f} bb")
    if ci["value"] is not None:
        print(f"Ritmo: {ci['value']:+.1f} bb/100, margem de 95% de {ci['lo']:+.0f} a {ci['hi']:+.0f}")
    print(f"Entrou em {s['vpip']:.0%} das mãos e aumentou antes do flop em {s['pfr']:.0%}")
    tail = ("todas lidas no texto do MCP, não no do treino" if s.get("mode") == "mcp"
            else f"{s['unfamiliar']} fora do padrão do treino")
    print(f"{s['decisions']} decisões: {s['failed']} sem resposta a tempo, {s['adjusted']} ajustadas, {tail}")
    print(f"Tempo por decisão: {s['seconds_median']:.1f} s (mediana), {s['seconds_max']:.1f} s (máximo)")
    for name, g in s["by_situation"].items():
        acts = ", ".join(f"{a} {n}" for a, n in sorted(g["actions"].items(), key=lambda x: -x[1]))
        print(f"  {name}: {g['decisions']} decisões ({acts}); resultado dessas {g['hands']} mãos: {g['net_bb']:+.1f} bb")


def all_hands(url: str, code: str) -> list[dict]:
    hands: list[dict] = []
    while page := _request("GET", url, f"/api/sessions/{code}/hands?limit=100&after={hands[-1]['hand'] if hands else 0}",
                           retry_seconds=10)["hands"]:
        hands += page
    return hands


# ---------------------------------------------------------------- linha de comando


def run(url: str, model, *, key: str | None = None, join: str | None = None, create: int | None = None,
        name: str = "qwen-poker", out_root: Path = ROOT / "results" / "arena", mcp: bool = False,
        show: bool = True) -> dict:
    seat = None
    if create:
        seat = create_session(url, name, create)
    elif join:
        seat = join_session(url, join, name)
    client = ArenaClient(url, seat["player_key"] if seat else key)
    view = client.view()
    code, number = view["session"]["code"], view["seat"]
    name = view["session"]["players"][number]["name"]
    out = out_root / f"{code}-{name}{'-mcp' if mcp else ''}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name} na sessão {code}. Assista em {client.base_url}/#/watch/{code}", flush=True)
    if create:
        start_session(url, code, seat["player_key"])
    elif view["status"] == "lobby":
        print("Esperando o criador da sessão iniciar a partida...", flush=True)

    last_hand = 0

    def on_event(event: dict) -> None:
        nonlocal last_hand
        if event["type"] != "action":
            return print_event(event)
        hand = int(event["decision_id"][1:].split("-")[0])
        if hand // 10 > last_hand // 10:
            print(f"  mão {hand}", flush=True)
        last_hand = hand

    with open(out / "decisions.jsonl", "a", encoding="utf-8") as log:
        if mcp:
            from .mcp_mode import McpPlayer

            player = McpPlayer(client.base_url + "/mcp", seat["player_key"] if seat else key, model, log, show)
            player.play()
            final = {"standings": session_info(url, code)["standings"]}
        else:
            player = Player(model, log)
            final = client.play(player, on_event)
    hands = all_hands(url, code)
    summary = {"session": code, "name": name, "mode": "mcp" if mcp else "http", "standings": final["standings"],
               **summarize(player.decisions, hands, number)}
    (out / "hands.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hands), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(summary, final["standings"])
    print(f"\nTudo salvo em {out}")
    return summary


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="python -m arena_agent", description="Joga na PokerLLMArena com o modelo treinado")
    p.add_argument("--url", default="http://127.0.0.1:8000", help="endereço da arena")
    how = p.add_mutually_exclusive_group()
    how.add_argument("--create", type=int, metavar="MÃOS", help="cria uma partida contra os bots e já começa")
    how.add_argument("--join", metavar="CÓDIGO", help="entra na sessão de outra pessoa")
    how.add_argument("--key", help="chave pk_... criada na página; melhor usar a variável ARENA_KEY")
    p.add_argument("--name", default="qwen-poker", help="nome na mesa (com --create ou --join)")
    p.add_argument("--run", default="sft-qwen3.5-4b-210", help="treino em runs/ de onde sai o endereço dos pesos")
    p.add_argument("--model-path", help="outros pesos: tinker://.../sampler_weights/...")
    p.add_argument("--mcp", action="store_true", help="joga pelo MCP da arena: o modelo chama a ferramenta act")
    p.add_argument("--thinking", action="store_true", help="com --mcp: deixa o modelo raciocinar (mais lento)")
    p.add_argument("--quiet", action="store_true", help="com --mcp: não mostra cada mesa")
    args = p.parse_args(argv)
    key = args.key or os.environ.get("ARENA_KEY")
    if not (args.create or args.join or key):
        p.error("diga como entrar: --create 100, --join CÓDIGO ou --key pk_...")

    path = args.model_path or latest_weights(args.run)
    print(f"Carregando {path} ...", flush=True)
    try:
        if args.mcp:
            from .mcp_mode import ToolModel

            model = ToolModel(path, thinking=args.thinking)
            model([{"role": "user", "content": "ping"}], 120)  # a primeira resposta é a mais lenta
        else:
            model = TinkerModel(path)
            model("ping", 120)  # a primeira resposta é a mais lenta: faça antes de o relógio existir
        run(args.url, model, key=key, join=args.join, create=args.create, name=args.name, mcp=args.mcp,
            show=not args.quiet)
        print(f"Tinker: {model.tokens_in} tokens de entrada, {model.tokens_out} de saída")
    except ArenaError as e:
        print(f"Erro da arena: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrompido.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
