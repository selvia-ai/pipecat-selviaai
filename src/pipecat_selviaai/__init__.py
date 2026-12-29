#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Selvia AI for Pipecat: a realistic 3D avatar that speaks for your bot.

See https://selviaai.com/docs for the avatars, the API key and prices.
"""

from pipecat_selviaai.errors import SelviaAIError
from pipecat_selviaai.expressions import EXPRESSIONS, Expression
from pipecat_selviaai.room import LiveKitRoom
from pipecat_selviaai.version import __version__
from pipecat_selviaai.video import SelviaAIVideoService

__all__ = [
    "EXPRESSIONS",
    "Expression",
    "LiveKitRoom",
    "SelviaAIError",
    "SelviaAIVideoService",
    "__version__",
]
