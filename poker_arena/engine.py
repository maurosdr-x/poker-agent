"""Rules of one 6-max No-Limit Hold'em hand, on top of PokerKit. No I/O, no clock. Contract: PROTOCOL.md."""

from __future__ import annotations

import random

from pokerkit import Automation, ChipsPushing, Mode, NoLimitTexasHoldem

SB, BB, STACK, SEATS = 50, 100, 10_000, 6
POSITIONS = ("BTN", "SB", "BB", "UTG", "HJ", "CO")  # clockwise from the button
FULL_DECK = tuple(r + s for r in "23456789TJQKA" for s in "cdhs")
_STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}  # by number of board cards

# Dealing and showing are done by hand: cards come from our deck, and everybody shows (PokerKit would muck losers).
_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.BET_COLLECTION,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


class IllegalAction(ValueError):
    """The action is not allowed now; the message says what is."""


def new_deck(rng: random.Random | None = None) -> list[str]:
    deck = list(FULL_DECK)
    (rng or random.SystemRandom()).shuffle(deck)
    return deck


def position_of(seat: int, button: int) -> str:
    return POSITIONS[(seat - button) % SEATS]


class Hand:
    """One hand, from the blinds to the payout.

    While it is in progress, `pot + sum(stacks) == SEATS * STACK`.
    Once `done`, `stacks` already include the winnings (they sum to SEATS * STACK), `street_bets` are zero,
    and `pot` is the size of the pot that was awarded, without the uncalled bet. `street` is where the hand ended.
    """

    def __init__(self, button: int, deck: list[str]):
        if type(button) is not int or not 0 <= button < SEATS:
            raise ValueError(f"button must be 0..{SEATS - 1}, got {button!r}")
        used = list(deck[: 2 * SEATS + 5])
        if len(set(used) & set(FULL_DECK)) != 2 * SEATS + 5:
            raise ValueError(f"the deck must start with {2 * SEATS + 5} distinct valid cards")

        self.button = button
        self.hole = [used[2 * s : 2 * s + 2] for s in range(SEATS)]
        self.board: list[str] = []
        self.folded = [False] * SEATS
        self.history: list[dict] = []
        self._runout = used[2 * SEATS :]
        self._put_in = [0] * SEATS  # whole hand, by seat

        self._state = NoLimitTexasHoldem.create_state(
            _AUTOMATIONS, True, 0, (SB, BB), BB, STACK, SEATS,
            mode=Mode.TOURNAMENT,  # a single runout, no pointless folds
        )
        for player in range(SEATS):
            self._state.deal_hole("".join(self.hole[self._seat(player)]), player)
        self._record(self._seat(0), "post_sb", SB, SB)
        self._record(self._seat(1), "post_bb", BB, BB)

    # PokerKit's players go from the small blind (0) to the button (5).
    def _seat(self, player: int) -> int:
        return (self.button + 1 + player) % SEATS

    def _by_seat(self, values) -> list[int]:
        return [values[(seat - self.button - 1) % SEATS] for seat in range(SEATS)]

    @property
    def done(self) -> bool:
        return not self._state.status

    @property
    def actor(self) -> int | None:
        player = self._state.actor_index
        return None if player is None else self._seat(player)

    @property
    def street(self) -> str:
        return _STREETS[len(self.board)]

    @property
    def stacks(self) -> list[int]:
        return self._by_seat(self._state.stacks)

    @property
    def street_bets(self) -> list[int]:
        return self._by_seat(self._state.bets)

    @property
    def pot(self) -> int:
        if not self.done:
            return sum(self._put_in)
        called = sorted(self._put_in)[-2]  # anything above the second largest contribution was returned
        return sum(min(chips, called) for chips in self._put_in)

    def legal(self) -> dict:
        state = self._state
        to_call = state.checking_or_calling_amount  # None when nobody has to act
        lowest = state.min_completion_betting_or_raising_to_amount
        highest = state.max_completion_betting_or_raising_to_amount
        return {
            "fold": bool(to_call),
            "check": to_call == 0,
            "call": to_call or None,
            "raise": None if lowest is None else {"min": lowest, "max": highest},
        }

    def apply(self, action: str, amount: int | None = None) -> dict:
        """Play for the current actor. `amount` is the raise-TO total; the other actions ignore it."""
        action, amount = self._normalize(action, amount)  # raises before anything changes
        seat, state = self.actor, self._state
        before = state.stacks[state.actor_index]
        added = 0
        if action == "fold":
            state.fold()
            self.folded[seat] = True
        elif action == "raise":
            added = amount - state.bets[state.actor_index]
            state.complete_bet_or_raise_to(amount)
        else:
            added = amount or 0
            state.check_or_call()
        entry = self._record(seat, action, amount, added, all_in=added == before)
        self._advance()
        return dict(entry)

    def _normalize(self, action, amount) -> tuple[str, int | None]:
        """Validate and reduce to fold | check | call | raise with its history amount."""
        if self.done:
            raise IllegalAction("the hand is over")
        legal = self.legal()
        call, limits = legal["call"], legal["raise"]
        if action == "allin":
            action, amount = ("raise", limits["max"]) if limits else ("call", None)
        elif action == "bet":
            action = "raise"

        if action == "fold":
            if not legal["fold"]:
                raise IllegalAction("there is no bet to fold to; check is free")
            return "fold", None
        if action == "check":
            if not legal["check"]:
                raise IllegalAction(f"cannot check facing a bet; call {call}, raise or fold")
            return "check", None
        if action == "call":
            if call is None:
                raise IllegalAction("there is nothing to call; use check")
            return "call", call
        if action == "raise":
            if limits is None:
                raise IllegalAction(f"raising is not possible now; call {call} or fold")
            # type() instead of isinstance() also rejects bool
            if type(amount) is not int or not limits["min"] <= amount <= limits["max"]:
                raise IllegalAction(
                    f"raise needs an integer amount (total to raise TO on this street) "
                    f"from {limits['min']} to {limits['max']}, got {amount!r}"
                )
            return "raise", amount
        raise IllegalAction(f"unknown action {action!r}; use fold, check, call, raise, bet or allin")

    def _record(self, seat: int, action: str, amount: int | None, added: int, all_in: bool = False) -> dict:
        self._put_in[seat] += added
        entry = {
            "street": self.street,
            "seat": seat,
            "position": position_of(seat, self.button),
            "action": action,
            "amount": amount,
            "all_in": all_in,
        }
        self.history.append(entry)
        return entry

    def _advance(self) -> None:
        """Deal and show until somebody has to act or the hand is over."""
        state = self._state
        while state.status and state.actor_index is None:
            if state.showdown_index is not None:
                state.show_or_muck_hole_cards(True)
                continue
            if state.card_burning_status:
                state.burn_card("??")  # PokerKit insists on a burn; an unknown card uses none of ours
            dealt = len(self.board)
            cards = self._runout[dealt : dealt + state.board_dealing_count]
            state.deal_board("".join(cards))
            self.board += cards

    def result(self) -> dict:
        if not self.done:
            raise RuntimeError("the hand is still in progress")
        live = [seat for seat in range(SEATS) if not self.folded[seat]]
        # Not "net > 0": in a split pot a winner may just get their own chips back.
        winners = {
            self._seat(player)
            for operation in self._state.operations
            if isinstance(operation, ChipsPushing)
            for player, chips in enumerate(operation.amounts)
            if chips
        }
        return {
            "net": [stack - STACK for stack in self.stacks],
            "winners": sorted(winners),
            "showdown": {str(seat): list(self.hole[seat]) for seat in live} if len(live) > 1 else {},
            "board": list(self.board),
        }
