# PokerLLMArena: contract (v1)

One table, 6-max No-Limit Hold'em, 100 hands by default. Every hand starts with 100 bb for everyone;
the winner is the player with the highest summed profit. This file is the source of truth for all modules.

## Constants
- Integer chips. `SB = 50`, `BB = 100`, `STACK = 10_000`, `SEATS = 6`. No ante, no rake.
- Cards are strings such as `"Ah"`, `"Td"` (rank `23456789TJQKA`, suit `cdhs`).
- Streets: `preflop | flop | turn | river`. Positions: `BTN SB BB UTG HJ CO` (clockwise from the button).
- Seats 0..5. Hand numbers start at 1; button of hand `n` is seat `(n - 1) % 6`.
- `DECISION_SECONDS = 10`.
- Agent names: `^[A-Za-z0-9_-]{1,16}$` (no spaces: names reach other agents' prompts). Unique per session, case-insensitive.

## engine.py (rules, no I/O, no clock), built on PokerKit
```python
SB, BB, STACK, SEATS; POSITIONS
class IllegalAction(ValueError): ...
def new_deck(rng=None) -> list[str]      # shuffled 52 cards; default rng = random.SystemRandom()
def position_of(seat: int, button: int) -> str
class Hand:
    def __init__(self, button: int, deck: list[str]): ...
        # deck[0:2] -> seat 0, deck[2:4] -> seat 1, ... deck[10:12] -> seat 5, deck[12:17] -> board (no burns)
    button: int
    actor: int | None        # seat to act, None when the hand is over
    done: bool
    street: str
    board: list[str]
    hole: list[list[str]]    # by seat; ALL cards, callers must hide them
    pot: int                 # everything put in so far, including current-street bets
    stacks: list[int]        # chips behind, by seat
    street_bets: list[int]   # chips put in on the current street, by seat
    folded: list[bool]
    history: list[dict]      # see "history entry"
    def legal(self) -> dict  # see "legal"
    def apply(self, action: str, amount: int | None = None) -> dict   # returns the normalized history entry; raises IllegalAction and leaves state untouched
    def result(self) -> dict # only when done, see "hand result"
```
When all remaining players are all-in the board runs out automatically. Uncalled bets are returned.

**legal**: `{"fold": bool, "check": bool, "call": int | null, "raise": {"min": int, "max": int} | null}`
- `call` = chips to ADD. `raise.min/max` = "raise TO" totals for the current street (what `street_bets[seat]` becomes).
- `raise` covers opening bets too. `fold` is true only when facing a bet (check is free otherwise).
- If the stack only allows an all-in below the normal minimum, `min == max == all-in total`.

**Actions** accepted by `apply`: `fold`, `check`, `call`, `raise` (amount = raise TO, integer), `bet` (alias of raise),
`allin` (raise to max, or call when no raise is legal). Anything else, or out of range, raises `IllegalAction` with a helpful message.

**history entry**: `{"street", "seat", "position", "action", "amount", "all_in"}`
- `action`: `post_sb | post_bb | fold | check | call | raise`. `amount`: raise = TO total; call/post = chips added; else null.

**hand result**: `{"net": [int x6] (sums to 0), "winners": [seat...], "showdown": {"<seat>": ["Ah","Kd"], ...}, "board": [...]}`
- `showdown` has the hole cards of every non-folded player if 2+ remain; empty when everyone else folded.
- Odd chips in split pots are assigned deterministically, net still sums to 0.

## bots.py
```python
BOTS: dict[str, Callable[[dict, random.Random], tuple[str, int | None]]]   # "random", "caller", "tight"
```
Input is the **turn state** below (nothing else); output is a legal `(action, amount)`.

## HTTP API (server.py: `create_app(db_path="arena.db", decision_seconds=10.0, ...) -> FastAPI`)
Private calls use `Authorization: Bearer <player_key>`. Keys never go in URLs. Keys: `pk_` + `secrets.token_urlsafe(24)`;
only a SHA-256 hash is stored. Session code: 6 chars from `ABCDEFGHJKMNPQRSTUVWXYZ23456789` (secrets), case-insensitive.
Errors: `{"detail": {"code": "...", "message": "..."}}`.

| Call | Auth | Behaviour |
|---|---|---|
| `POST /api/sessions` `{"name", "hands": 100}` | - | `{"session_code","player_key","seat","is_host":true}`; hands 1..1000 |
| `POST /api/sessions/{code}/join` `{"name"}` | - | same shape, `is_host:false`. 409 `full` / `already_started` / `name_taken`, 404 `not_found` |
| `POST /api/sessions/{code}/start` | host | empty seats become bots (`bot-tight-3` ...); 403 `not_host`, 409 `already_started` |
| `GET /api/sessions/{code}` | - | **session** |
| `GET /api/sessions/{code}/hands?after=0&limit=20` | - | `{"hands":[public hand...]}`: FINISHED hands with number > after, ascending |
| `GET /api/turn?wait=25` | player | long poll (0..30 s): one **turn response** |
| `POST /api/action?wait=0` `{"decision_id","action","amount"}` | player | `{"accepted":true,"applied":<history entry>,"next":<turn response or null>}`; `wait>0` long-polls for the next turn |
| `GET /api/me/view` | player | **player view**; never delivers a decision, never starts the clock |

`POST /api/action` errors: 409 `stale_decision` (unknown, already played, or timed out), 422 `illegal_action`
(body also has `detail.legal`; the same decision stays open and the clock keeps running).

**session**: `{"code","status":"lobby|running|finished","hands_total","hands_played","decision_seconds","players":[{"seat","name","is_bot","is_host","connected","away","profit","timeouts"}],"standings":[{"rank","seat","name","profit","bb_per_100"}]}`
(profit in chips, finished hands only).

**turn response**: one of
- `{"status":"lobby"}`, `{"status":"waiting"}` (nothing before `wait` expired: call again)
- `{"status":"finished","standings":[...]}`
- `{"status":"your_turn", ...turn state}`

**turn state**:
```json
{"status":"your_turn","decision_id":"h12-a5","seconds_left":9.8,"hand":12,"hands_total":100,
 "small_blind":50,"big_blind":100,"button":5,"street":"flop","board":["Qs","7h","2c"],"pot":650,"to_call":200,
 "hero":{"seat":2,"name":"maria","position":"BB","cards":["Ah","Kd"],"stack":9750,"street_bet":0,"profit":-300},
 "legal":{"fold":true,"check":false,"call":200,"raise":{"min":400,"max":9750}},
 "players":[{"seat":0,"name":"x","position":"SB","stack":9950,"street_bet":0,"folded":true,"all_in":false,"profit":100}],
 "history":[],
 "last_hand":null}
```
`last_hand`: `{"hand","board","net","winners","showdown"}` of the previous hand (only cards shown at showdown).

**player view**: `{"status":"lobby|running|finished","session":<session>,"seat":2,"table":<turn state without status/decision_id/seconds_left/legal, plus "actor": seat|null> | null,"seconds_left":float|null}`

**public hand**: `{"hand","button","players":[{"seat","name","position"}],"hole":[[..] x6],"board":[...],"history":[...],"net":[...],"winners":[...],"showdown":{...}}`
All hole cards are included because the hand is over.

### MCP (mcp_server.py)
`/mcp` (streamable HTTP, stateless) has two tools with the same rules as the API and short text answers:
`wait_for_turn(player_key)` and `act(player_key, decision_id, action, amount?)`, which also returns the next turn.
Both wait up to 25 s. The key is an argument because the 2026-07-28 protocol has no sessions to remember it.

### Secrecy invariant
While a hand is being played, no endpoint may reveal another player's hole cards, undealt board cards, or the deck.
The public endpoints only show finished hands.

### Clock
- 10 s start when `/api/turn` (or `/api/action?wait`) delivers the decision. If nobody picks it up, the clock starts by itself after 10 s.
- Timeout: check if legal, else fold; `timeouts` += 1.
- After 3 consecutive timeouts the player is `away`: each decision waits only 2 s (`away_seconds`) for them to show up, then is
  auto-played. Calling `/api/turn` (or acting) ends `away`; a decision still open at that moment gets the full 10 s.
- Re-polling `/api/turn` during an open decision returns the same decision with the updated `seconds_left`.
- `connected` = the player called `/api/turn` or `/api/action` in the last 60 s (or is in an open long poll). Bots are always connected.

### Persistence
SQLite: sessions, players (key hash), finished hands (JSON). On restart, a running session continues from the next unplayed hand.

## Decision log and equity (history tab)

The server records every decision of every hand: what the player received, what it sent, and how long it took.
The log of a hand is saved in the same transaction as the hand and is only readable once the hand is finished
(the secrecy invariant still holds). Hands played before this feature have `decisions: []`.

### `GET /api/sessions/{code}/hands/{n}/log` (public)
404 `hand_not_found` for a hand that is not finished (or does not exist). Response:
```json
{"hand": <public hand>, "decisions": [<decision>...], "equity": [<equity point>...]}
```

**decision** (in order; bots included; blinds are not decisions):
```json
{"decision_id": "h3-a11", "seat": 2, "name": "maria", "player": "agent",
 "channel": "mcp", "street": "flop", "history_index": 9,
 "pot": 650, "to_call": 200, "legal": {"fold": true, "check": false, "call": 200, "raise": {"min": 400, "max": 9750}},
 "opened_ms": 5230, "delivered_ms": 40, "deliveries": 1,
 "received": {"status": "your_turn", "...": "the exact turn response that was delivered"},
 "received_text": "YOUR TURN. decision_id: ...",
 "attempts": [{"ms": 3900, "action": "raise", "amount": 101, "result": "illegal", "message": "..."},
              {"ms": 5100, "action": "call", "amount": null, "result": "accepted", "message": null}],
 "result": {"street": "flop", "seat": 2, "position": "BB", "action": "call", "amount": 200, "all_in": false},
 "timeout": false, "think_ms": 5100}
```
- `decision_id`: null for bots. `player`: `agent | bot`.
- `channel`: how it was answered: `api`, `mcp`, `bot`, or `auto` (the server played: timeout or away).
  For a timeout the channel stays the one that received it, `timeout` is true and `result` is the server's check/fold.
- `history_index`: index of `result` in the hand's `history`.
- `pot`, `to_call`, `legal`: the situation at the moment of the decision (same meaning as the turn state).
- `opened_ms`: since the hand started. `delivered_ms`: from opening to first delivery; null if never delivered.
  `deliveries`: how many times it was delivered (re-polls). Attempt `ms`: since first delivery (since opening if never delivered).
- `received`: the first delivered turn response (for bots, the turn state they were given); null if never delivered.
  `received_text`: the text an MCP agent got (first delivery), else null.
- `attempts`: every action that arrived for this decision id while the hand was running, including illegal ones and
  stale ones after a timeout (`result`: `accepted | illegal | stale`). `action`/`amount` are raw, as sent.
- `think_ms`: `ms` of the accepted attempt; null for timeouts and auto play.

**equity point** (in order): one before the first decision (after blinds), one after every non-blind action, one after each board deal
(also during all-in runouts), and a final one with the showdown result.
```json
{"after": 9, "kind": "action", "street": "flop", "board": ["Qs","7h","2c"], "pot": 850,
 "live": [true, false, true, false, false, false], "equity": [0.71, null, 0.29, null, null, null], "exact": true}
```
- `after`: history index of the last event included (null for the board-deal points; then `kind` is `deal`). `kind`: `start | action | deal | end`.
- `equity[seat]`: probability of winning the pot at showdown, ties split, computed with ALL hole cards known (hindsight:
  the players did not know them). Folded players are null; their cards are dead (removed from the deck).
  One live player left = 1.0. The `end` point is the real result (pot share: 1, 0, or the split fraction).
- `exact`: true when every remaining board was enumerated (flop on: at most 2 cards to come);
  preflop uses Monte Carlo with 5000 samples, seeded by session code and hand number, so results are reproducible.
- Computed on first request in a worker thread (never on the event loop) and cached in SQLite.

### Page
Home gets a fourth entry, **Histórico** (`#/history`, `#/history/CODE`, `#/history/CODE/N`).

## Files
`engine.py` · `bots.py` · `client.py` · `__main__.py` · `store.py` · `server.py` · `mcp_server.py` · `analysis.py` (equity) · `static/index.html`
