from .base import Task
from .level0_legality import Legality
from .level1_knowledge import Equity, HandCategory, HandCompare, Outs, PotOdds
from .level2_decisions import PushFold, RiverCall
from .sixmax import Legality6Max, PushFold6Max, RiverCall6Max

TASKS: dict[str, Task] = {
    t.name: t
    for t in [Legality6Max(), HandCompare(), HandCategory(), Outs(), PotOdds(), Equity(), PushFold6Max(),
              RiverCall6Max(), Legality(), PushFold(), RiverCall()]
}

GAME = "6max"  # the game the project targets; heads-up tasks only run when asked for


def tasks_for(game: str) -> list[str]:
    return [n for n, t in TASKS.items() if t.game in ("any", game)]


__all__ = ["GAME", "TASKS", "Task", "tasks_for"]
