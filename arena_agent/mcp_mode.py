"""Modo --mcp: um mini agente de terminal que joga pelo MCP da arena, como o Claude Code faria.

    arena (/mcp)  --wait_for_turn-->  texto da mesa  -->  modelo no Tinker, com a ferramenta `act`
    arena (/mcp)  <------act--------  chamada de ferramenta escrita pelo modelo

O agente lê as ferramentas do próprio servidor (tools/list) e mostra ao modelo só `act`, sem o campo
player_key: a chave fica com o agente e é acrescentada em cada chamada, então o modelo nunca a vê.
Aqui o modelo lê a mesa no texto do MCP, não no texto do PokerBench em que foi treinado.
"""

from __future__ import annotations

import copy
import json
import re
import time
import urllib.error
import urllib.request

PROTOCOL = "2025-06-18"
MARGIN = 1.5  # segundos guardados para a chamada chegar à arena

SYSTEM = """You play one seat at a 6-max No-Limit Hold'em table. Blinds 50/100; every hand starts with 10000 chips.
Each user message is the table when it is your turn. Answer only by calling the act tool, at once, with no explanation.
Copy the decision_id. Use only actions listed under Legal. For raise (also used to bet), amount is your TOTAL bet
on this street, in chips, between the limits shown."""


class McpError(Exception):
    pass


class McpClient:
    """Cliente MCP mínimo (HTTP + JSON-RPC), só biblioteca padrão. O servidor da arena não guarda sessão."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self._id = 0
        self.instructions = ""

    def _post(self, body: dict, timeout: float) -> dict | None:
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL, "User-Agent": "arena-agent-mcp"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as response:
                raw = response.read().decode()
                kind = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as e:
            raise McpError(f"HTTP {e.code} do servidor MCP") from None
        if "id" not in body:
            return None  # notificação: o servidor responde 202 sem corpo
        messages = ([json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:")]
                    if "event-stream" in kind else [json.loads(raw)])
        for message in messages:
            if message.get("id") == body["id"]:
                if "error" in message:
                    raise McpError(message["error"].get("message", "erro do servidor MCP"))
                return message["result"]
        raise McpError("o servidor MCP não respondeu à chamada")

    def _rpc(self, method: str, params: dict | None = None, timeout: float = 15) -> dict:
        self._id += 1
        return self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}, timeout)

    def initialize(self) -> dict:
        result = self._rpc("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                          "clientInfo": {"name": "arena-agent", "version": "1"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, 15)
        self.instructions = result.get("instructions", "")
        return result

    def list_tools(self) -> list[dict]:
        return self._rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict, timeout: float = 45) -> tuple[str, bool]:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments}, timeout)
        text = "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        return text, bool(result.get("isError"))


def model_tools(tools: list[dict]) -> list[dict]:
    """As ferramentas do servidor no formato de chat, só `act` e sem player_key, com o esquema simplificado."""
    out = []
    for tool in tools:
        if tool["name"] != "act":
            continue  # esperar a vez é trabalho do agente, não do modelo
        schema = copy.deepcopy(tool["inputSchema"])
        schema["properties"].pop("player_key", None)
        schema["required"] = [r for r in schema.get("required", []) if r != "player_key"]
        for prop in schema["properties"].values():
            for noise in ("maxLength", "default"):
                prop.pop(noise, None)
            if "anyOf" in prop:  # int | null -> integer: modelos pequenos lidam melhor com um tipo só
                prop["type"] = next(t["type"] for t in prop.pop("anyOf") if t["type"] != "null")
        out.append({"type": "function", "function": {"name": tool["name"], "description": tool.get("description", ""),
                                                     "parameters": schema}})
    return out


# ---------------------------------------------------------------- texto do modelo -> chamada


def parse_tool_call(text: str | None) -> dict | None:
    """Lê a chamada no formato do Qwen (<tool_call><function=act><parameter=...>) ou em JSON."""
    found = re.search(r"<tool_call>(.*?)(?:</tool_call>|$)", text or "", re.S)
    if not found:
        return None
    body = found[1].strip()
    if body.startswith("{"):
        try:
            data = json.loads(body)
            name, args = data["name"], data.get("arguments") or {}
            args = json.loads(args) if isinstance(args, str) else args
        except (ValueError, KeyError, TypeError):
            return None
    else:
        name = re.search(r"<function=([\w-]+)>", body)
        if not name:
            return None
        name = name[1]
        args = {k: v.strip() for k, v in re.findall(r"<parameter=([\w-]+)>(.*?)</parameter>", body, re.S)}
    if "amount" in args:
        try:
            args["amount"] = None if args["amount"] in (None, "", "null") else round(float(args["amount"]))
        except (TypeError, ValueError):
            args["amount"] = None
    return {"name": name, "arguments": args}


def visible_text(text: str | None) -> str:
    """O que o modelo escreveu fora do raciocínio e da chamada."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S)
    text = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S)
    return " ".join(text.replace("<|im_end|>", "").split())


class ToolModel:
    """Modelo do Tinker com ferramentas, usando o template de chat do próprio modelo."""

    def __init__(self, model_path: str, thinking: bool = False):
        import tinker
        from tinker import types

        self._types = types
        self._client = tinker.ServiceClient().create_sampling_client(model_path=model_path)
        self.tok = self._client.get_tokenizer()
        self.thinking = thinking
        self.tools: list[dict] = []
        self._params = types.SamplingParams(max_tokens=1024 if thinking else 160, temperature=0.0,
                                            stop=[self.tok.convert_tokens_to_ids("<|im_end|>")])
        self.tokens_in = self.tokens_out = 0

    def __call__(self, messages: list[dict], timeout: float) -> str:
        ids = self.tok.apply_chat_template(messages, tools=self.tools or None, add_generation_prompt=True,
                                           tokenize=True, return_dict=False, enable_thinking=self.thinking)
        self.tokens_in += len(ids)
        future = self._client.sample(prompt=self._types.ModelInput.from_ints(ids), num_samples=1,
                                     sampling_params=self._params)
        tokens = future.result(timeout=timeout).sequences[0].tokens
        self.tokens_out += len(tokens)
        return self.tok.decode(tokens, skip_special_tokens=False)


# ---------------------------------------------------------------- o jogador


def _turn(text: str) -> dict | None:
    """Os campos do texto YOUR TURN de que o agente precisa."""
    if "YOUR TURN" not in text:
        return None
    part = text[text.index("YOUR TURN"):]
    hand = re.search(r"Hand (\d+)/\d+, (\w+)", part)
    legal = re.search(r"Legal: (.*)", part)
    return {"text": part, "decision_id": re.search(r"decision_id: (\S+)", part)[1],
            "seconds_left": float(m[1]) if (m := re.search(r"\((\d+(?:\.\d+)?) s left\)", part)) else 10.0,
            "hand": int(hand[1]) if hand else 0, "street": hand[2] if hand else "?",
            "cards": (re.search(r"cards (\S+ \S+)", part) or [None, ""])[1].split(),
            "legal": legal[1] if legal else ""}


def finished(text: str) -> bool:
    return text.startswith("FINISHED") or "\nFINISHED" in text


class McpPlayer:
    def __init__(self, mcp_url: str, key: str, model, log=None, show: bool = True):
        self.mcp, self.key, self.model, self.log, self.show = McpClient(mcp_url), key.strip(), model, log, show
        self.decisions: list[dict] = []

    def _say(self, text: str) -> None:
        if self.show:
            print(text.replace(self.key, "pk_***"), flush=True)

    def setup(self) -> None:
        self.mcp.initialize()
        tools = self.mcp.list_tools()
        names = {t["name"] for t in tools}
        if not {"wait_for_turn", "act"} <= names:
            raise McpError(f"o servidor MCP não tem wait_for_turn e act (tem: {', '.join(sorted(names))})")
        if hasattr(self.model, "tools"):
            self.model.tools = model_tools(tools)
        self._say(f"MCP conectado: ferramentas {', '.join(sorted(names))}. O modelo recebe só act.")

    def play(self) -> str:
        self.setup()
        text, _ = self.mcp.call_tool("wait_for_turn", {"player_key": self.key})
        while not finished(text):
            turn = _turn(text)
            if turn is None:  # LOBBY ou WAITING
                text, _ = self.mcp.call_tool("wait_for_turn", {"player_key": self.key})
                continue
            text = self._decide(turn)
        self._say("\n" + text[text.index("FINISHED"):])
        return text

    def _decide(self, turn: dict) -> str:
        started = time.monotonic()
        deadline = started + max(1.0, turn["seconds_left"] - MARGIN)
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": turn["text"]}]
        self._say("\n" + "\n".join("  " + line for line in turn["text"].splitlines()))
        notes, raw, answer = [], None, None
        for attempt in range(2):
            left = deadline - time.monotonic()
            if left < 1.0:
                notes.append("sem tempo para perguntar de novo")
                break
            try:
                raw = self.model(messages, left)
            except Exception as e:
                notes.append(f"modelo sem resposta: {type(e).__name__}")
                break
            call = parse_tool_call(raw)
            if not call or call["name"] != "act" or "action" not in call["arguments"]:
                notes.append("o modelo não chamou act")
                break
            args = {k: call["arguments"][k] for k in ("action", "amount") if call["arguments"].get(k) is not None}
            if call["arguments"].get("decision_id") != turn["decision_id"]:
                notes.append("decision_id corrigido")
            answer, reply = self._act(turn, args)
            if not reply.startswith("ILLEGAL"):
                return self._record(turn, raw, answer, notes, started, reply)
            notes.append(reply.split("\n")[0][:160])
            messages += [{"role": "assistant", "content": visible_text(raw) or "(called act)"},
                         {"role": "user", "content": reply + "\nCall act again now."}]
            answer = None
        # o modelo falhou: check se possível, senão fold (o que o relógio faria, só que sem gastar o tempo)
        answer, reply = self._act(turn, {"action": "check" if re.search(r"\bcheck\b", turn["legal"]) else "fold"})
        return self._record(turn, raw, answer, notes, started, reply, failed=True)

    def _act(self, turn: dict, args: dict) -> tuple[dict, str]:
        text, _ = self.mcp.call_tool("act", {"player_key": self.key, "decision_id": turn["decision_id"], **args})
        return args, text

    def _record(self, turn, raw, answer, notes, started, reply, failed=False) -> str:
        late = reply.startswith("TOO LATE")
        row = {"decision_id": turn["decision_id"], "hand": turn["hand"], "street": turn["street"],
               "cards": turn["cards"], "situation": "via MCP", "answer": raw, "action": answer["action"],
               "amount": answer.get("amount"), "adjusted": "; ".join(notes + (["chegou tarde"] if late else [])) or None,
               "failed": failed or late, "seconds": round(time.monotonic() - started, 2), "prompt": turn["text"]}
        self.decisions.append(row)
        if self.log:
            self.log.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.log.flush()
        said = visible_text(raw)
        move = answer["action"] + (f" {answer['amount']}" if answer.get("amount") is not None else "")
        self._say(f"  → act({move})  {row['seconds']:.1f} s" + (f"  [{row['adjusted']}]" if row["adjusted"] else "")
                  + (f"\n    modelo: {said[:200]}" if said else ""))
        return reply
