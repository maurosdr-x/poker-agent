"""HTTP server of the arena. The contract is PROTOCOL.md.

Everything runs on one event loop and game state only changes between awaits, so no locks are needed:
each decision is closed exactly once, by `Arena.act` or by its timer, whichever runs first.
All endpoints and dependencies must stay `async def` (FastAPI runs plain functions in threads).
"""

import asyncio
import copy
import hashlib
import json
import logging
import random
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.routing import Route

from . import analysis, bots, engine, mcp_server
from .store import Store

log = logging.getLogger("poker_arena")
INDEX = Path(__file__).parent / "static" / "index.html"
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
AWAY_AFTER = 3             # consecutive timeouts
DISCONNECT_CHECK = 1.0     # how often an open long poll checks that its client is still there
MAX_ATTEMPTS = 100         # per decision in the log; more are not recorded
MAX_RAW = 200              # longest raw action/amount kept in the log (JSON characters)


def error(status: int, code: str, message: str, **extra) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message, **extra})


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def normalize_action(action: str, amount: Any) -> tuple[str, Any]:
    """Forgive harmless LLM formatting: "FOLD", "all-in", 650.0, "650". The engine judges everything else."""
    action = action.strip().lower()
    if re.fullmatch(r"all[-_ ]in", action):
        action = "allin"
    if isinstance(amount, float) and amount.is_integer():
        amount = int(amount)
    elif isinstance(amount, str) and (number := re.fullmatch(r"\s*([0-9]{1,18})(\.0*)?\s*", amount)):
        amount = int(number[1])
    return action, amount


def ms(seconds: float) -> int:
    return int(round(seconds * 1000))


def raw(value: Any) -> Any:
    """A copy of a value an agent sent, safe to store: itself if it is small JSON, else a (cut) string."""
    try:
        text = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return str(value)[:MAX_RAW]
    return json.loads(text) if len(text) <= MAX_RAW else text[:MAX_RAW]


def to_call(h: engine.Hand, seat: int) -> int:
    return 0 if h.folded[seat] or h.done else min(max(h.street_bets) - h.street_bets[seat], h.stacks[seat])


# ---------------------------------------------------------------- state

@dataclass
class Player:
    seat: int
    name: str
    bot: str | None = None
    profit: int = 0
    timeouts: int = 0
    streak: int = 0              # consecutive timeouts
    away: bool = False
    polls: int = 0               # open long polls
    last_seen: float = float("-inf")


@dataclass
class Record:
    """One decision of the log (PROTOCOL.md "decision"): `data` is what gets stored, the rest is bookkeeping."""
    data: dict
    opened: float                # loop time
    delivered: float | None = None
    channel: str | None = None   # of the first delivery


@dataclass
class Decision:
    id: str
    seat: int
    auto_start: float            # the clock starts here if nobody picks the decision up
    closed: asyncio.Future
    deadline: float = 0.0
    delivered: bool = False
    timer: asyncio.TimerHandle | None = None
    record: Record | None = None


@dataclass
class Session:
    code: str
    hands_total: int
    status: str = "lobby"
    players: list[Player] = field(default_factory=list)
    hands_played: int = 0
    last_hand: dict | None = None
    hand: engine.Hand | None = None         # the hand being played: never expose it directly
    epoch: int = 0
    decision: Decision | None = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    started: float = 0.0                                    # loop time when the current hand was dealt
    log: list[Record] = field(default_factory=list)         # decisions of the current hand
    log_ids: dict[str, Record] = field(default_factory=dict)

    def notify(self):
        self.changed.set()
        self.changed = asyncio.Event()


# ---------------------------------------------------------------- game

class Arena:
    def __init__(self, store: Store, decision_seconds: float, pickup_seconds: float, away_seconds: float,
                 connected_seconds: float, max_running: int):
        self.store = store
        self.decision_seconds = decision_seconds
        self.pickup_seconds = pickup_seconds
        self.away_seconds = away_seconds
        self.connected_seconds = connected_seconds
        self.max_running = max_running
        self.sessions: dict[str, Session] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.rng = random.Random(secrets.randbits(64))     # bots only; decks come from SystemRandom
        self.equity_jobs: dict[tuple[str, int], asyncio.Task] = {}

    # ---- lobby

    def get(self, code: str) -> Session:
        code = code.upper()
        if code not in self.sessions:
            row = self.store.session(code)
            if row is None:
                raise error(404, "not_found", f"No session with code {code[:12]!r}.")
            last = self.store.last_hand(code)
            self.sessions[code] = Session(
                code, row["hands_total"], row["status"],
                [Player(r["seat"], r["name"], r["bot"], r["profit"], r["timeouts"], r["streak"], bool(r["away"]))
                 for r in self.store.players(code)],
                hands_played=last["hand"] if last else 0, last_hand=last and self.summary(last))
        return self.sessions[code]

    def authenticate(self, key: str) -> tuple[Session, Player]:
        found = self.store.find_key(hash_key(key.strip()))
        if not found:
            raise error(401, "unauthorized", "Send your player key in the header 'Authorization: Bearer pk_...'.")
        s = self.get(found[0])
        return s, s.players[found[1]]

    def create(self, name: str, hands: int) -> tuple[Session, Player, str]:
        code = None
        while code is None or self.store.session(code):
            code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(6))
        key = "pk_" + secrets.token_urlsafe(24)
        self.store.create_session(code, hands, name, hash_key(key))
        s = self.get(code)
        return s, s.players[0], key

    def join(self, s: Session, name: str) -> tuple[Session, Player, str]:
        if s.status != "lobby":
            raise error(409, "already_started", "This match has already started.")
        if len(s.players) >= engine.SEATS:
            raise error(409, "full", "All seats are taken.")
        if self.name_taken(s, name):
            raise error(409, "name_taken", f"The name {name!r} is already used in this session.")
        key = "pk_" + secrets.token_urlsafe(24)
        p = Player(len(s.players), name)
        self.store.add_player(s.code, p.seat, name, hash_key(key))
        s.players.append(p)
        return s, p, key

    @staticmethod
    def name_taken(s: Session, name: str) -> bool:
        return name.lower() in {p.name.lower() for p in s.players}

    def start(self, s: Session):
        if s.status != "lobby":
            raise error(409, "already_started", "This match has already started.")
        if len(self.tasks) >= self.max_running:
            raise error(503, "server_busy", "Too many matches are running. Try again later.")
        kinds, fill = list(bots.BOTS), []
        for seat in range(len(s.players), engine.SEATS):
            kind = kinds[(seat - 1) % len(kinds)]
            name = f"bot-{kind}-{seat}"
            while self.name_taken(s, name):      # a human may have picked a bot's name
                name += "x"
            fill.append(Player(seat, name, kind))
        self.store.start_session(s.code, [(p.seat, p.name, p.bot) for p in fill])
        s.players += fill
        s.status = "running"
        self.launch(s)
        s.notify()

    # ---- match loop

    def launch(self, s: Session):
        task = self.tasks[s.code] = asyncio.create_task(self.run(s))
        task.add_done_callback(lambda _: self.tasks.pop(s.code, None))

    async def run(self, s: Session):
        while s.status == "running":
            try:
                s.epoch = self.store.next_epoch(s.code)
                while s.status == "running":
                    await self.play_hand(s)
            except Exception:        # void the hand and deal it again rather than leaving the table stuck
                log.exception("session %s: hand %d failed, dealing it again", s.code, s.hands_played + 1)
                self.close_decision(s)
                await asyncio.sleep(1)

    async def play_hand(self, s: Session):
        number = s.hands_played + 1
        hand = s.hand = engine.Hand((number - 1) % engine.SEATS, engine.new_deck())
        s.started, s.log, s.log_ids = asyncio.get_running_loop().time(), [], {}     # a voided hand drops its log
        while not hand.done:
            p = s.players[hand.actor]
            if p.bot:
                self.play_bot(s, p)
            else:
                await self.ask(s, p)
            await asyncio.sleep(0)       # let other requests and matches run
        self.finish_hand(s, number, hand)

    def play_bot(self, s: Session, p: Player):
        hand, length = s.hand, len(s.hand.history)
        state = self.turn_state(s, p)
        r = self.open_record(s, p, None)
        r.delivered, r.channel = r.opened, "bot"
        r.data.update(channel="bot", delivered_ms=0, deliveries=1, received=copy.deepcopy(state))
        out = sent = None
        try:
            out = bots.BOTS[p.bot](state, self.rng)
            sent = out if isinstance(out, (tuple, list)) and len(out) == 2 else (out, None)
            hand.apply(*out)
            self.attempt(r, *sent, "accepted", None)
        except Exception as e:
            log.warning("session %s: bot %s failed (%r), playing check/fold", s.code, p.name, e)
            if sent is not None:
                self.attempt(r, *sent, "illegal", str(e) or repr(e))
            if len(hand.history) == length:
                self.check_or_fold(hand)
        self.close_record(r, hand, length, "bot", timeout=False)

    @staticmethod
    def check_or_fold(hand: engine.Hand) -> dict:
        return hand.apply("check" if hand.legal()["check"] else "fold")

    def finish_hand(self, s: Session, number: int, hand: engine.Hand):
        r = hand.result()
        record = {"hand": number, "button": hand.button,
                  "players": [{"seat": p.seat, "name": p.name, "position": engine.position_of(p.seat, hand.button)}
                              for p in s.players],
                  "hole": hand.hole, "board": r["board"], "history": hand.history,
                  "net": r["net"], "winners": r["winners"], "showdown": r["showdown"]}
        finished = number >= s.hands_total
        self.store.save_hand(s.code, record, [
            {"seat": p.seat, "profit": p.profit + r["net"][p.seat], "timeouts": p.timeouts, "streak": p.streak,
             "away": p.away} for p in s.players], finished, [x.data for x in s.log])
        s.log, s.log_ids = [], {}
        for p in s.players:
            p.profit += r["net"][p.seat]
        s.hands_played, s.last_hand, s.hand = number, self.summary(record), None
        if finished:
            s.status = "finished"
            s.notify()

    @staticmethod
    def summary(record: dict) -> dict:
        return {k: record[k] for k in ("hand", "board", "net", "winners", "showdown")}

    # ---- decision log (PROTOCOL.md "Decision log and equity")

    def open_record(self, s: Session, p: Player, decision_id: str | None) -> Record:
        h, now = s.hand, asyncio.get_running_loop().time()
        r = Record({"decision_id": decision_id, "seat": p.seat, "name": p.name, "player": "bot" if p.bot else "agent",
                    "channel": None, "street": h.street, "history_index": None, "pot": h.pot,
                    "to_call": to_call(h, p.seat), "legal": h.legal(), "opened_ms": ms(now - s.started),
                    "delivered_ms": None, "deliveries": 0, "received": None, "received_text": None, "attempts": [],
                    "result": None, "timeout": False, "think_ms": None}, now)
        s.log.append(r)
        if decision_id:
            s.log_ids[decision_id] = r
        return r

    @staticmethod
    def attempt(r: Record, action: Any, amount: Any, result: str, message: str | None):
        attempts = r.data["attempts"]
        if len(attempts) < MAX_ATTEMPTS:
            since = r.opened if r.delivered is None else r.delivered
            attempts.append({"ms": ms(asyncio.get_running_loop().time() - since), "action": raw(action),
                             "amount": raw(amount), "result": result, "message": message})

    @staticmethod
    def close_record(r: Record, hand: engine.Hand, index: int, channel: str, timeout: bool):
        accepted = [a for a in r.data["attempts"] if a["result"] == "accepted"]
        r.data.update(channel=channel, history_index=index, result=dict(hand.history[index]), timeout=timeout,
                      think_ms=accepted[-1]["ms"] if accepted and not timeout else None)

    def record_text(self, s: Session, p: Player, decision_id: str, text: str):
        """The text an MCP agent got with the first delivery of a decision (mcp_server calls this)."""
        r = s.log_ids.get(decision_id)
        if r and r.data["seat"] == p.seat and r.channel == "mcp" and r.data["received_text"] is None:
            r.data["received_text"] = text

    # ---- decisions and clock

    async def ask(self, s: Session, p: Player):
        """Open a decision and wait until `act` or the timer closes it.
        An away player only gets away_seconds to show up; `deliver` then gives the full clock."""
        loop = asyncio.get_running_loop()
        auto_start = loop.time() + (self.away_seconds if p.away else self.pickup_seconds)
        d = s.decision = Decision(f"h{s.hands_played + 1}-a{s.epoch * 1000 + len(s.hand.history)}", p.seat,
                                  auto_start, loop.create_future())
        d.record = self.open_record(s, p, d.id)
        self.set_deadline(s, d, d.auto_start + (0 if p.away else self.decision_seconds))
        s.notify()
        try:
            await d.closed
        finally:
            d.timer.cancel()

    def set_deadline(self, s: Session, d: Decision, when: float):
        if d.timer:
            d.timer.cancel()
        d.deadline = when
        d.timer = asyncio.get_running_loop().call_at(when, self.expire, s, d)

    def close_decision(self, s: Session, exc: Exception | None = None):
        d, s.decision = s.decision, None
        if d:
            d.timer.cancel()
            if not d.closed.done():
                d.closed.set_exception(exc) if exc else d.closed.set_result(None)

    def expire(self, s: Session, d: Decision):
        if s.decision is not d:
            return
        p, failure = s.players[d.seat], None
        try:
            index = len(s.hand.history)
            self.check_or_fold(s.hand)
            self.close_record(d.record, s.hand, index, d.record.channel or "auto", timeout=True)
            p.timeouts += 1
            p.streak += 1
            p.away = p.streak >= AWAY_AFTER
        except Exception as e:       # reported by the match loop
            failure = e
        self.close_decision(s, failure)

    def act(self, s: Session, p: Player, decision_id: str, action: str, amount: Any, channel: str = "api") -> dict:
        d = s.decision
        if d is None or d.seat != p.seat or d.id != decision_id:
            message = ("This decision was already played, timed out, or never existed. "
                       "Call /api/turn for the current one.")
            r = s.log_ids.get(decision_id) if s.hand else None
            if r and r.data["seat"] == p.seat:
                self.attempt(r, action, amount, "stale", message)
            raise error(409, "stale_decision", message)
        index = len(s.hand.history)
        try:
            applied = dict(s.hand.apply(*normalize_action(action, amount)))
        except engine.IllegalAction as e:
            self.attempt(d.record, action, amount, "illegal", str(e))
            raise error(422, "illegal_action", str(e), legal=s.hand.legal())
        self.attempt(d.record, action, amount, "accepted", None)
        self.close_record(d.record, s.hand, index, channel, timeout=False)
        p.streak, p.away = 0, False
        self.close_decision(s)
        return applied

    async def poll(self, s: Session, p: Player, wait: float, request: Request | None = None,
                   channel: str = "api") -> dict:
        """Long poll. Delivering is idempotent: the decision stays open until it is played or times out."""
        if p.away:
            p.away, p.streak = False, 0
        p.polls += 1
        until = time.monotonic() + wait
        try:
            while True:
                changed = s.changed
                if request and await request.is_disconnected():      # do not start the clock for a client that left
                    return {"status": "waiting"}
                if s.status == "finished":
                    return {"status": "finished", "standings": self.standings(s)}
                if s.decision and s.decision.seat == p.seat:
                    return self.deliver(s, p, channel)
                left = until - time.monotonic()
                if left <= 0:
                    return {"status": "lobby" if s.status == "lobby" else "waiting"}
                try:
                    await asyncio.wait_for(changed.wait(), min(left, DISCONNECT_CHECK))
                except TimeoutError:
                    pass
        finally:
            p.polls -= 1
            p.last_seen = time.monotonic()

    def deliver(self, s: Session, p: Player, channel: str = "api") -> dict:
        d, now = s.decision, asyncio.get_running_loop().time()
        if not d.delivered:
            d.delivered = True
            if now < d.auto_start:
                self.set_deadline(s, d, now + self.decision_seconds)
        turn = {"status": "your_turn", "decision_id": d.id, "seconds_left": self.seconds_left(d),
                **self.turn_state(s, p)}
        r = d.record
        r.data["deliveries"] += 1
        if r.delivered is None:
            r.delivered, r.channel = now, channel
            r.data.update(delivered_ms=ms(now - r.opened), received=copy.deepcopy(turn))
        return turn

    def seconds_left(self, d: Decision | None) -> float | None:
        """None while the clock of the open decision has not started."""
        now = asyncio.get_running_loop().time()
        if d is None or (not d.delivered and now < d.auto_start):
            return None
        return round(max(0.0, d.deadline - now), 2)

    # ---- history tab

    async def hand_log(self, s: Session, number: int) -> dict:
        """Public log of a finished hand. Its equity is computed once, in a worker thread, then read from SQLite;
        concurrent first requests share the same computation."""
        found = self.store.hand_log(s.code, number) if 1 <= number <= s.hands_total else None
        if found is None:
            raise error(404, "hand_not_found", f"Hand {number} of session {s.code} is not finished or does not exist.")
        hand, decisions, equity = found
        if equity is None:
            job = (s.code, number)
            if job not in self.equity_jobs:
                self.equity_jobs[job] = asyncio.create_task(self.compute_equity(s.code, hand))
                self.equity_jobs[job].add_done_callback(lambda _: self.equity_jobs.pop(job, None))
            equity = await asyncio.shield(self.equity_jobs[job])
        return {"hand": hand, "decisions": decisions, "equity": equity}

    async def compute_equity(self, code: str, hand: dict) -> list[dict]:
        equity = await asyncio.to_thread(analysis.timeline, hand, f"{code}:{hand['hand']}")
        self.store.save_equity(code, hand["hand"], equity)
        return equity

    # ---- what each side may see

    def table(self, s: Session, p: Player) -> dict:
        """The current hand as seen by p. The only hole cards in here are p's own."""
        h, seat = s.hand, p.seat
        return {
            "hand": s.hands_played + 1, "hands_total": s.hands_total, "small_blind": engine.SB, "big_blind": engine.BB,
            "button": h.button, "street": h.street, "board": list(h.board), "pot": h.pot, "to_call": to_call(h, seat),
            "hero": {"seat": seat, "name": p.name, "position": engine.position_of(seat, h.button),
                     "cards": list(h.hole[seat]), "stack": h.stacks[seat], "street_bet": h.street_bets[seat],
                     "profit": p.profit},
            "players": [{"seat": q.seat, "name": q.name, "position": engine.position_of(q.seat, h.button),
                         "stack": h.stacks[q.seat], "street_bet": h.street_bets[q.seat], "folded": h.folded[q.seat],
                         "all_in": h.stacks[q.seat] == 0 and not h.folded[q.seat], "profit": q.profit}
                        for q in s.players],
            "history": copy.deepcopy(h.history), "last_hand": copy.deepcopy(s.last_hand)}

    def turn_state(self, s: Session, p: Player) -> dict:
        return {**self.table(s, p), "legal": s.hand.legal()}

    def player_view(self, s: Session, p: Player) -> dict:
        table = {**self.table(s, p), "actor": s.hand.actor} if s.hand else None
        return {"status": s.status, "session": self.public(s), "seat": p.seat, "table": table,
                "seconds_left": self.seconds_left(s.decision)}

    def standings(self, s: Session) -> list[dict]:
        per_100 = 100 / engine.BB / max(1, s.hands_played)
        profits = [p.profit for p in s.players]
        return [{"rank": 1 + sum(x > p.profit for x in profits), "seat": p.seat, "name": p.name, "profit": p.profit,
                 "bb_per_100": round(p.profit * per_100, 2)}
                for p in sorted(s.players, key=lambda p: (-p.profit, p.seat))]

    def public(self, s: Session) -> dict:
        seen_after = time.monotonic() - self.connected_seconds
        return {"code": s.code, "status": s.status, "hands_total": s.hands_total, "hands_played": s.hands_played,
                "decision_seconds": self.decision_seconds,
                "players": [{"seat": p.seat, "name": p.name, "is_bot": p.bot is not None, "is_host": p.seat == 0,
                             "connected": bool(p.bot or p.polls or p.last_seen >= seen_after), "away": p.away,
                             "profit": p.profit, "timeouts": p.timeouts} for p in s.players],
                "standings": self.standings(s)}


# ---------------------------------------------------------------- HTTP

Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,16}$")]
Wait = Annotated[float, Query(ge=0, le=30, allow_inf_nan=False)]


class CreateBody(BaseModel):
    name: Name
    hands: int = Field(100, ge=1, le=1000)


class JoinBody(BaseModel):
    name: Name


class ActionBody(BaseModel):
    decision_id: str = Field(max_length=64)
    action: str = Field(max_length=64)
    amount: Any = None       # a bad amount is an illegal_action, which shows the legal options


def create_app(db_path="arena.db", decision_seconds: float = 10.0, *, pickup_seconds: float | None = None,
               away_seconds: float = 2.0, connected_seconds: float = 60.0, rate_limit_per_minute: int | None = 30,
               max_running_sessions: int = 20) -> FastAPI:
    """pickup_seconds: how long a decision waits for its player before the clock starts by itself
    (default: decision_seconds). away_seconds: the same for an away player, who is then auto-played.
    rate_limit_per_minute: create/join calls per IP, None = off."""
    arena: Arena = None  # type: ignore[assignment]  # set by the lifespan

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        nonlocal arena
        store = Store(db_path)
        arena = app.state.arena = Arena(store, decision_seconds,
                                        decision_seconds if pickup_seconds is None else pickup_seconds,
                                        away_seconds, connected_seconds, max_running_sessions)
        for code in store.running():
            arena.launch(arena.get(code))
        app.state.mcp = mcp_server.build(arena)      # its manager can only run once, so one per lifespan
        try:
            async with app.state.mcp.run():
                yield
        finally:
            tasks = list(arena.tasks.values()) + list(arena.equity_jobs.values())
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            store.close()

    app = FastAPI(title="PokerLLMArena", lifespan=lifespan)
    hits: dict[str, int] = {}
    window = 0

    async def rate_limit(request: Request):
        nonlocal window
        if rate_limit_per_minute is None:
            return
        minute = int(time.monotonic() // 60)
        if minute != window:
            window = minute
            hits.clear()
        ip = request.client.host if request.client else "?"
        hits[ip] = hits.get(ip, 0) + 1
        if hits[ip] > rate_limit_per_minute:
            raise error(429, "rate_limited", "Too many sessions created or joined. Wait a minute.")

    async def current_player(authorization: Annotated[str | None, Header()] = None) -> tuple[Session, Player]:
        scheme, _, key = (authorization or "").partition(" ")
        return arena.authenticate(key if scheme.lower() == "bearer" else "")

    Me = Annotated[tuple[Session, Player], Depends(current_player)]

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, exc: RequestValidationError):
        message = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return JSONResponse({"detail": {"code": "invalid_request", "message": message}}, 422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_, exc: StarletteHTTPException):
        detail = exc.detail
        if not isinstance(detail, dict):     # raised by the framework: unknown route, wrong method
            codes = {404: "not_found", 405: "method_not_allowed"}
            detail = {"code": codes.get(exc.status_code, "http_error"), "message": str(detail)}
        return JSONResponse({"detail": detail}, exc.status_code, headers=exc.headers)

    def joined(s: Session, p: Player, key: str) -> dict:
        return {"session_code": s.code, "player_key": key, "seat": p.seat, "is_host": p.seat == 0}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def index():
        try:
            return HTMLResponse(INDEX.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return HTMLResponse("The arena API is running, but poker_arena/static/index.html is missing.", 404)

    @app.post("/api/sessions", dependencies=[Depends(rate_limit)])
    async def create_session(body: CreateBody):
        return joined(*arena.create(body.name, body.hands))

    @app.post("/api/sessions/{code}/join", dependencies=[Depends(rate_limit)])
    async def join_session(code: str, body: JoinBody):
        return joined(*arena.join(arena.get(code), body.name))

    @app.post("/api/sessions/{code}/start")
    async def start_session(code: str, me: Me):
        s = arena.get(code)
        if me[0] is not s or me[1].seat != 0:
            raise error(403, "not_host", "Only the player who created the session can start it.")
        arena.start(s)
        return arena.public(s)

    @app.get("/api/sessions/{code}")
    async def get_session(code: str):
        return arena.public(arena.get(code))

    @app.get("/api/sessions/{code}/hands")
    async def get_hands(code: str, after: Annotated[int, Query(ge=0, le=1000)] = 0,
                        limit: Annotated[int, Query(ge=1, le=100)] = 20):
        return {"hands": arena.store.hands(arena.get(code).code, after, limit)}

    @app.get("/api/sessions/{code}/hands/{number}/log")
    async def get_hand_log(code: str, number: int):
        return await arena.hand_log(arena.get(code), number)

    @app.get("/api/turn")
    async def get_turn(request: Request, me: Me, wait: Wait = 25):
        return await arena.poll(*me, wait, request)

    @app.post("/api/action")
    async def post_action(request: Request, body: ActionBody, me: Me, wait: Wait = 0):
        s, p = me
        p.last_seen = time.monotonic()
        applied = arena.act(s, p, body.decision_id, body.action, body.amount)
        return {"accepted": True, "applied": applied,
                "next": await arena.poll(s, p, wait, request) if wait > 0 else None}

    class McpEndpoint:      # an instance, so that Starlette treats it as a plain ASGI app with all HTTP methods
        async def __call__(self, scope, receive, send):
            await app.state.mcp.handle_request(scope, receive, send)

    app.router.routes.append(Route("/mcp", McpEndpoint()))

    @app.get("/api/me/view")
    async def get_view(me: Me):
        return arena.player_view(*me)

    return app
