#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""What the service needs from its connection to the avatar, whichever way the picture takes."""

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass
class LinkCallbacks:
    """News about the avatar.

    Parameters:
        on_started: An utterance has begun; its id.
        on_finished: An utterance is over, said to the end or cut; its id.
        on_dropped: The connection broke: what was being said is lost. It is being restored.
        on_lost: The avatar is gone for good; why, as far as known.
    """

    on_started: Callable[[str], Awaitable[None]]
    on_finished: Callable[[str], Awaitable[None]]
    on_dropped: Callable[[], Awaitable[None]]
    on_lost: Callable[[str], Awaitable[None]]


class AvatarLink(ABC):
    """Carries the bot's speech to the avatar and reports what became of it."""

    @property
    def up(self) -> bool:
        """Whether the avatar can be spoken with now; False while a connection is being restored."""
        return True

    @abstractmethod
    async def connect(self, session: dict):
        """Reach the avatar of a session that was just started; returns once it can speak.

        Args:
            session: The API's answer.
        """

    @abstractmethod
    async def close(self):
        """Let go of the avatar."""

    @abstractmethod
    async def speak(self, utterance: str, pcm: bytes):
        """Add sound to an utterance; the first piece opens it.

        Args:
            utterance: Its id.
            pcm: Mono 16 bit sound.
        """

    @abstractmethod
    async def end(self, utterance: str):
        """The utterance has no more sound.

        Args:
            utterance: Its id.
        """

    @abstractmethod
    async def interrupt(self):
        """Fall silent at once and forget everything that was still to be said."""

    @abstractmethod
    async def describe(self, utterance: str, *, text: str = "", words: list | None = None):
        """What the sound says; the avatar's face follows it.

        Args:
            utterance: Its id.
            text: The text.
            words: ``[word, seconds]`` pairs, when the voice reports word times.
        """

    @abstractmethod
    async def cue(self, expression: str, *, intensity: float, utterance=None, at=None):
        """Show an expression.

        Args:
            expression: Its name.
            intensity: 0 to 1.
            utterance: The utterance it belongs to, the current one if None.
            at: Seconds into the utterance, now if None.
        """

    @abstractmethod
    async def listen(self, listening: bool):
        """Look like somebody who listens, or stop it.

        Args:
            listening: Whether the visitor is speaking.
        """
