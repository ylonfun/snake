"""Registrable routing for scene interaction commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

from .controls import InteractionCommand

if TYPE_CHECKING:
    from .env import Snake3DEnv


@dataclass
class InteractionResult:
    handled: bool
    object_name: str | None = None
    message: str = ""


InteractionHandler = Callable[
    [InteractionCommand, "Snake3DEnv"],
    InteractionResult,
]


class InteractionRouter:
    def __init__(self) -> None:
        self._handlers: dict[
            Literal["pick", "touch", "poke"], InteractionHandler
        ] = {}

    def register(
        self,
        kind: Literal["pick", "touch", "poke"],
        handler: InteractionHandler,
    ) -> None:
        self._handlers[kind] = handler

    def dispatch(
        self,
        command: InteractionCommand,
        env: Snake3DEnv,
    ) -> InteractionResult:
        handler = self._handlers.get(command.kind)
        if handler is None:
            return InteractionResult(False, None, "no handler registered")
        return handler(command, env)