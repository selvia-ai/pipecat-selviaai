#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The expressions the avatar can show."""

from typing import Literal, get_args

Expression = Literal[
    "warmth",
    "welcome",
    "enthusiasm",
    "playful",
    "curiosity",
    "question",
    "surprise",
    "confidence",
    "authority",
    "thoughtful",
    "thinking",
    "reflective",
    "concern",
    "apology",
    "discomfort",
    "decline",
]
"""An expression the avatar can show."""

EXPRESSIONS: tuple[Expression, ...] = get_args(Expression)
"""Every expression the avatar can show."""

DELIVERY_EXPRESSIONS: dict[str, Expression] = {
    "warm": "warmth",
    "grateful": "warmth",
    "happy": "enthusiasm",
    "excited": "enthusiasm",
    "curious": "curiosity",
    "confident": "confidence",
    "surprised": "surprise",
    "sympathetic": "concern",
    "sad": "concern",
    "apologetic": "apology",
    "angry": "discomfort",
    "fearful": "discomfort",
    "scared": "discomfort",
    "disgusted": "discomfort",
    "contemptuous": "decline",
}
"""What the avatar shows for each delivery of Pipecat's expressive conversation. A delivery that is
not here leaves the choice to the avatar, which follows the words."""


def expression_for(delivery: list[str] | None) -> Expression | None:
    """The expression of the first delivery name that has one.

    Args:
        delivery: The delivery a TTS service reports for a word.

    Returns:
        The expression, or None.
    """
    for name in delivery or []:
        if name in DELIVERY_EXPRESSIONS:
            return DELIVERY_EXPRESSIONS[name]
    return None
