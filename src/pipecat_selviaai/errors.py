#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""What can go wrong with an avatar."""


class SelviaAIError(Exception):
    """The avatar couldn't be started, reached or changed.

    Attributes:
        code: What went wrong, e.g. ``concurrency_limit`` or ``no_capacity``
            (https://selviaai.com/docs/api/reference/errors). None when no answer came.
        status_code: The HTTP status of the answer, None when there was none.
    """

    def __init__(self, message: str, *, code: str | None = None, status_code: int | None = None):
        """Initialize the error.

        Args:
            message: What went wrong, in words.
            code: The API's error code.
            status_code: The HTTP status of the answer.
        """
        super().__init__(message)
        self.code = code
        self.status_code = status_code
