"""SQLite persistence: sessions, players (key hashes only), finished hands and their decision logs."""
from __future__ import annotations

import json
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    code TEXT PRIMARY KEY,
    hands_total INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'lobby',
    epoch INTEGER NOT NULL DEFAULT -1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS players (
    code TEXT NOT NULL REFERENCES sessions(code),
    seat INTEGER NOT NULL,
    name TEXT NOT NULL COLLATE NOCASE,
    key_hash TEXT UNIQUE,
    bot TEXT,
    profit INTEGER NOT NULL DEFAULT 0,
    timeouts INTEGER NOT NULL DEFAULT 0,
    streak INTEGER NOT NULL DEFAULT 0,
    away INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (code, seat),
    UNIQUE (code, name)
);
CREATE TABLE IF NOT EXISTS hands (
    code TEXT NOT NULL REFERENCES sessions(code),
    number INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (code, number)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS hand_logs (
    code TEXT NOT NULL,
    number INTEGER NOT NULL,
    decisions TEXT NOT NULL,
    equity TEXT,
    PRIMARY KEY (code, number)
) WITHOUT ROWID;
"""


class Store:
    """Every write method is one short transaction. Use from a single thread at a time."""

    def __init__(self, path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    def create_session(self, code, hands_total, name, key_hash):
        with self.db:
            self.db.execute("INSERT INTO sessions (code, hands_total) VALUES (?, ?)", (code, hands_total))
            self._add_player(code, 0, name, key_hash, None)

    def add_player(self, code, seat, name, key_hash):
        with self.db:
            self._add_player(code, seat, name, key_hash, None)

    def start_session(self, code, bots):
        """bots: [(seat, name, kind)] for the empty seats."""
        with self.db:
            for seat, name, kind in bots:
                self._add_player(code, seat, name, None, kind)
            self.db.execute("UPDATE sessions SET status = 'running' WHERE code = ?", (code,))

    def _add_player(self, code, seat, name, key_hash, bot):
        self.db.execute("INSERT INTO players (code, seat, name, key_hash, bot) VALUES (?, ?, ?, ?, ?)",
                        (code, seat, name, key_hash, bot))

    def next_epoch(self, code) -> int:
        """Counts how often the match loop (re)started, so decision ids never repeat after a restart."""
        with self.db:
            self.db.execute("UPDATE sessions SET epoch = epoch + 1 WHERE code = ?", (code,))
        return self.db.execute("SELECT epoch FROM sessions WHERE code = ?", (code,)).fetchone()[0]

    def save_hand(self, code, record, players, finished, decisions=None):
        """Atomic: the hand, its decision log, each player's counters ({seat, profit, timeouts, streak, away})
        and the status."""
        with self.db:
            self.db.execute("INSERT INTO hands (code, number, data) VALUES (?, ?, ?)",
                            (code, record["hand"], _dumps(record)))
            if decisions is not None:
                self.db.execute("INSERT INTO hand_logs (code, number, decisions) VALUES (?, ?, ?)",
                                (code, record["hand"], _dumps(decisions)))
            self.db.executemany("UPDATE players SET profit = :profit, timeouts = :timeouts, streak = :streak, "
                                "away = :away WHERE code = :code AND seat = :seat",
                                [{**p, "code": code} for p in players])
            if finished:
                self.db.execute("UPDATE sessions SET status = 'finished' WHERE code = ?", (code,))

    def session(self, code) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM sessions WHERE code = ?", (code,)).fetchone()

    def players(self, code) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM players WHERE code = ? ORDER BY seat", (code,)).fetchall()

    def running(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT code FROM sessions WHERE status = 'running'")]

    def find_key(self, key_hash) -> tuple[str, int] | None:
        row = self.db.execute("SELECT code, seat FROM players WHERE key_hash = ?", (key_hash,)).fetchone()
        return (row["code"], row["seat"]) if row else None

    def hands(self, code, after=0, limit=20) -> list[dict]:
        rows = self.db.execute("SELECT data FROM hands WHERE code = ? AND number > ? ORDER BY number LIMIT ?",
                               (code, after, limit))
        return [json.loads(r[0]) for r in rows]

    def hand_log(self, code, number) -> tuple[dict, list, list | None] | None:
        """-> (public hand, decisions, equity or None if not computed yet); None if the hand is not saved.
        Hands saved before decision logs existed have no decisions."""
        row = self.db.execute("SELECT h.data, l.decisions, l.equity FROM hands h LEFT JOIN hand_logs l "
                              "ON l.code = h.code AND l.number = h.number WHERE h.code = ? AND h.number = ?",
                              (code, number)).fetchone()
        if row is None:
            return None
        return json.loads(row[0]), json.loads(row[1] or "[]"), row[2] and json.loads(row[2])

    def save_equity(self, code, number, equity):
        with self.db:
            self.db.execute("INSERT INTO hand_logs (code, number, decisions, equity) VALUES (?, ?, '[]', ?) "
                            "ON CONFLICT (code, number) DO UPDATE SET equity = excluded.equity",
                            (code, number, _dumps(equity)))

    def last_hand(self, code) -> dict | None:
        row = self.db.execute("SELECT data FROM hands WHERE code = ? ORDER BY number DESC LIMIT 1", (code,)).fetchone()
        return json.loads(row[0]) if row else None


def _dumps(value) -> str:
    return json.dumps(value, separators=(",", ":"))
