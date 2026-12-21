"""Cliente da PokerLLMArena. Um arquivo só, apenas biblioteca padrão: copie para junto do seu agente.

    from client import ArenaClient

    def decide(state):
        # state["hero"]["cards"], state["board"], state["pot"], state["to_call"], state["legal"], ...
        if state["legal"]["check"]:
            return "check"
        return "fold"                  # ou "call", ou ("raise", 650): raise é o TOTAL na rodada

    ArenaClient("https://arena.example", "pk_...").play(decide)
"""

from __future__ import annotations

import functools
import http.client
import json
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

HTTP_MARGIN = 15.0  # seconds added to the long-poll wait to get the HTTP timeout
RETRY_SECONDS = 120.0  # how long to insist when the server is unreachable or returns 5xx
MAX_BACKOFF = 5.0


class ArenaError(Exception):
    """An error answer from the arena. status 0 means the server could not be reached."""

    def __init__(self, status: int, code: str, message: str, detail: Any = None):
        super().__init__(f"{code}: {message}" + (f" (HTTP {status})" if status else ""))
        self.status, self.code, self.message, self.detail = status, code, message, detail


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would forward the player key to wherever a redirect points, so refuse redirects."""

    def redirect_request(self, *args, **kwargs):
        return None


@functools.lru_cache
def _opener(local: bool) -> urllib.request.OpenerDirector:
    """Cached: building one loads the system certificates, about 30 ms on Windows."""
    return urllib.request.build_opener(_NoRedirect, *([urllib.request.ProxyHandler({})] if local else []))


def _normalize_url(base_url: str) -> str:
    base_url = base_url.strip().rstrip("/")
    if "://" not in base_url:
        base_url = "http://" + base_url
    parts = urllib.parse.urlsplit(base_url)
    if parts.hostname == "localhost" and parts.scheme == "http":
        # On Windows "localhost" tries IPv6 first, which costs about 2 s on every request.
        base_url = base_url.replace("localhost", "127.0.0.1", 1)
    return base_url


def _error_from(status: int, raw: bytes) -> ArenaError:
    try:
        detail = json.loads(raw)["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    if isinstance(detail, dict):
        return ArenaError(status, str(detail.get("code", "error")), str(detail.get("message", "")), detail)
    if 300 <= status < 400:
        return ArenaError(status, "redirect", "o servidor redirecionou; use a URL final (https?) como base_url")
    return ArenaError(status, "error", str(detail or "resposta sem detalhes"), detail)


def _request(
    method: str,
    base_url: str,
    path: str,
    body: dict | None = None,
    key: str | None = None,
    wait: float = 0,
    retry_seconds: float = 0,
    on_retry: Callable[[str, float], None] | None = None,
) -> dict:
    """One JSON call. Connection errors, 429 and 5xx are retried with backoff for `retry_seconds`."""
    base = _normalize_url(base_url)
    headers = {"Accept": "application/json", "User-Agent": "poker-arena-client"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    opener = _opener(urllib.parse.urlsplit(base).hostname == "127.0.0.1")

    give_up_at = time.monotonic() + retry_seconds
    backoff = 0.25
    while True:
        try:
            request = urllib.request.Request(base + path, data=data, headers=headers, method=method)
            with opener.open(request, timeout=wait + HTTP_MARGIN) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as e:
            with e:
                try:
                    raw = e.read()
                except (OSError, http.client.HTTPException):
                    raw = b""
            error = _error_from(e.code, raw)
            if e.code < 500 and e.code != 429:
                raise error from None
        except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as e:
            # URLError, refused/reset connections and timeouts are all OSError.
            error = ArenaError(0, "connection_error", str(getattr(e, "reason", None) or e or type(e).__name__))
        if time.monotonic() + backoff > give_up_at:
            raise error
        if on_retry:
            on_retry(str(error), backoff)
        time.sleep(backoff)
        backoff = min(MAX_BACKOFF, backoff * 2)


# ---------------------------------------------------------------- sessions


def create_session(base_url: str, name: str, hands: int = 100) -> dict:
    """-> {"session_code", "player_key", "seat", "is_host"}. Keep player_key secret."""
    return _request("POST", base_url, "/api/sessions", {"name": name, "hands": hands})


def join_session(base_url: str, session_code: str, name: str) -> dict:
    return _request("POST", base_url, f"/api/sessions/{urllib.parse.quote(session_code, safe='')}/join", {"name": name})


def start_session(base_url: str, session_code: str, player_key: str) -> dict:
    """Only the host can start; empty seats become bots."""
    return _request("POST", base_url, f"/api/sessions/{urllib.parse.quote(session_code, safe='')}/start", {}, player_key)


def session_info(base_url: str, session_code: str) -> dict:
    return _request("GET", base_url, f"/api/sessions/{urllib.parse.quote(session_code, safe='')}", retry_seconds=10)


# ---------------------------------------------------------------- playing


def _split_decision(decision: Any) -> tuple[str, int | None]:
    """Accept "fold", ("raise", 650) or {"action": "raise", "amount": 650}."""
    amount = None
    if isinstance(decision, str):
        action = decision
    elif isinstance(decision, dict):
        action, amount = decision["action"], decision.get("amount")
    else:
        try:
            action, amount = decision
        except (TypeError, ValueError):
            raise ValueError(f"decide devolveu {decision!r}; esperado 'fold' ou ('raise', 650)") from None
    if not isinstance(action, str):
        raise ValueError(f"decide devolveu uma ação que não é texto: {action!r}")
    if amount is not None:
        amount = int(amount)
    return action.strip().lower(), amount


def _safe_action(state: dict) -> str:
    return "check" if state["legal"]["check"] else "fold"


def print_event(event: dict) -> None:
    """Default on_event: problems go to stderr, normal play is quiet."""
    if event["type"] in ("action", "finished"):
        return
    print(f"[arena] {event['type']}: {event['message']}", file=sys.stderr)
    if event.get("traceback"):
        print(event["traceback"], file=sys.stderr)


class ArenaClient:
    def __init__(self, base_url: str, player_key: str, retry_seconds: float = RETRY_SECONDS):
        self.base_url = _normalize_url(base_url)
        self.retry_seconds = retry_seconds
        self._key = player_key.strip()
        self._on_event: Callable[[dict], None] | None = None

    def __repr__(self) -> str:  # never shows the key
        return f"ArenaClient({self.base_url!r})"

    def _call(self, method: str, path: str, body: dict | None = None, wait: float = 0) -> dict:
        return _request(method, self.base_url, path, body, self._key, wait, self.retry_seconds, self._on_retry)

    def _on_retry(self, message: str, delay: float) -> None:
        (self._on_event or print_event)(
            {"type": "retry", "message": self._redact(f"{message}; nova tentativa em {delay:.2g}s")}
        )

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "pk_***") if self._key else text

    def turn(self, wait: float = 25) -> dict:
        """Long poll: {"status": "lobby" | "waiting" | "finished" | "your_turn", ...}."""
        return self._call("GET", f"/api/turn?wait={wait:g}", wait=wait)

    def act(self, decision_id: str, action: str, amount: int | None = None, wait: float = 0) -> dict:
        """-> {"accepted", "applied", "next"}; wait > 0 also waits for the next turn ("next")."""
        body = {"decision_id": decision_id, "action": action, "amount": amount}
        return self._call("POST", f"/api/action?wait={wait:g}", body, wait=wait)

    def view(self) -> dict:
        """The table from your seat. Never starts your clock."""
        return self._call("GET", "/api/me/view")

    def play(
        self, decide: Callable[[dict], Any], on_event: Callable[[dict], None] | None = None, wait: float = 25
    ) -> dict:
        """Play until the match is finished; returns {"status": "finished", "standings": [...]}.

        decide(state) returns "fold", "check", "call", "allin" or ("raise", total). If it raises, the hand is
        checked/folded. If the action is illegal it is called once more with state["error"] explaining why.
        on_event receives {"type", "message", ...}; types: action, decide_error, illegal_action, stale_decision,
        retry, finished.
        """
        self._on_event = on_event
        emit = on_event or print_event
        state: dict | None = None
        while True:
            if not state or state.get("status") in ("lobby", "waiting"):
                asked = time.monotonic()
                state = self.turn(wait)
                if state.get("status") in ("lobby", "waiting") and time.monotonic() - asked < 0.2:
                    time.sleep(0.5)  # the server answered without holding the request: do not hammer it
                continue
            if state["status"] == "finished":
                emit({"type": "finished", "message": "partida encerrada", "standings": state.get("standings")})
                return state
            state = self._play_turn(state, decide, emit, wait)

    def _play_turn(self, state: dict, decide: Callable, emit: Callable[[dict], None], wait: float) -> dict | None:
        """Answer one decision; returns the next turn response, or None to poll again."""
        decision_id = state["decision_id"]
        for attempt in ("decide", "decide again", "fallback"):
            action, amount = _safe_action(state), None
            if attempt != "fallback":
                try:
                    action, amount = _split_decision(decide(state))
                except Exception as e:
                    emit(
                        {
                            "type": "decide_error",
                            "decision_id": decision_id,
                            "message": self._redact(f"{type(e).__name__}: {e}; jogando {action}"),
                            "exception": e,
                            "traceback": self._redact(traceback.format_exc()),
                        }
                    )
            try:
                answer = self.act(decision_id, action, amount, wait=wait)
            except ArenaError as e:
                info = {"decision_id": decision_id, "action": action, "amount": amount, "message": e.message}
                if e.status == 409:
                    emit({"type": "stale_decision", **info})
                    return None
                if e.status != 422:
                    raise
                emit({"type": "illegal_action", **info})
                state = {**state, "error": e.message}
                if isinstance(e.detail, dict) and e.detail.get("legal"):
                    state["legal"] = e.detail["legal"]
                continue
            emit(
                {
                    "type": "action",
                    "decision_id": decision_id,
                    "action": action,
                    "amount": amount,
                    "applied": answer.get("applied"),
                    "message": action if amount is None else f"{action} {amount}",
                }
            )
            return answer.get("next")
        time.sleep(0.5)  # even check/fold was refused: let the clock resolve it, without hammering
        return None
