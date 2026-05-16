from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float


class Action(IntEnum):
    STOP = 0
    MOVE_FORWARD = 1
    MOVE_BACKWARD = 2
    STRAFE_LEFT = 3
    STRAFE_RIGHT = 4
    TURN_LEFT = 5
    TURN_RIGHT = 6
    SHOOT = 7
