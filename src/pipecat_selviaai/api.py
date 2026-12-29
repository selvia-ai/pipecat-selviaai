#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The few calls of the Selvia AI API that the service needs."""

import asyncio
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from loguru import logger

from pipecat_selviaai.errors import SelviaAIError

DEFAULT_API_URL = "https://talk.selviaai.com"

_ANSWER_TIMEOUT = 45.0
_CONNECT_TIMEOUT = 10.0
_STARTING_TIMEOUT = 180.0
_ATTEMPTS = 3


class SelviaAIAPI:
    """Starts, stops and changes avatar sessions."""

    def __init__(self, *, api_key: str, api_url: str = DEFAULT_API_URL):
        """Initialize the client.

        Args:
            api_key: Your Selvia AI API key.
            api_url: The API's address.
        """
        url = urlsplit(api_url)
        if url.scheme != "https" and url.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise SelviaAIError("api_url must start with https://")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._url = api_url.rstrip("/")

    async def start_session(
        self, payload: dict[str, Any], *, closed: asyncio.Event, on_waiting: Callable[[], None]
    ) -> dict:
        """Start a session; waits while an avatar is being started for it.

        Args:
            payload: The body of ``POST /v1/sessions``.
            closed: Ends the wait. Nothing is reserved during it.
            on_waiting: Called when an avatar has to be started first.

        Returns:
            The started session.
        """
        give_up_at = time.monotonic() + _STARTING_TIMEOUT
        while True:
            status, body = await self._send("POST", "/v1/sessions", payload)
            if status != 202:
                return body
            on_waiting()
            wait = float(body.get("retry_after") or 15)
            # ask again only when the answer still comes in time: a start can't be taken back
            if time.monotonic() + wait + _ANSWER_TIMEOUT > give_up_at:
                raise SelviaAIError("no avatar became free in time", code="no_capacity")
            logger.info(f"Selvia AI: an avatar is starting, asking again in {wait:.0f} s")
            try:
                await asyncio.wait_for(closed.wait(), wait)
            except TimeoutError:
                continue
            raise SelviaAIError("closed while the avatar was starting", code="closed")

    async def stop_session(self, session_id: str):
        """End a session, and with it its billing.

        Args:
            session_id: The session.
        """
        await self._send("POST", f"/v1/sessions/{session_id}/stop", None, timeout=5.0)

    async def get_session(self, session_id: str) -> dict:
        """The state of a session.

        Args:
            session_id: The session.

        Returns:
            Its status, and ``end_reason`` once it is over.
        """
        return (await self._send("GET", f"/v1/sessions/{session_id}", None, timeout=10.0))[1]

    async def change_stage(self, session_id: str, change: dict[str, Any]) -> dict:
        """Cut the camera or change the backdrop of a live session.

        Args:
            session_id: The session.
            change: Any of ``camera`` and ``backdrop``.

        Returns:
            The stage as it is now.
        """
        return (await self._send("POST", f"/v1/sessions/{session_id}/stage", change, timeout=15.0))[
            1
        ]

    async def _send(
        self, method: str, path: str, payload: dict | None, *, timeout: float = _ANSWER_TIMEOUT
    ) -> tuple[int, dict]:
        """One request, repeated only when it can't have arrived.

        A session that did start must not be started twice.
        """
        limits = aiohttp.ClientTimeout(total=timeout, sock_connect=_CONNECT_TIMEOUT)
        for attempt in range(1, _ATTEMPTS + 1):
            try:
                async with (
                    aiohttp.ClientSession(headers=self._headers, timeout=limits) as session,
                    session.request(method, self._url + path, json=payload) as response,
                ):
                    try:
                        body = await response.json(content_type=None)
                    except ValueError:
                        body = None
                    body = body if isinstance(body, dict) else {}
                    if response.status < 400:
                        return response.status, body
                    raise _error(response.status, body)
            except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as e:
                if attempt == _ATTEMPTS:
                    raise SelviaAIError("could not connect to the Selvia AI API") from e
                await asyncio.sleep(1.0)
            except (TimeoutError, aiohttp.ClientError) as e:
                raise SelviaAIError("the Selvia AI API did not answer") from e
        raise AssertionError("unreachable")


def _error(status: int, body: dict[str, Any]) -> SelviaAIError:
    detail = body.get("detail")
    code: str | None = None
    if isinstance(detail, dict):
        code, message = detail.get("code"), str(detail.get("message") or detail)
    elif isinstance(detail, list):  # a field that is not valid; its value stays out of the text
        message = "; ".join(
            f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}"
            for e in detail
            if isinstance(e, dict)
        )
    else:
        message = str(detail or f"HTTP {status}")
    return SelviaAIError(message, code=code, status_code=status)
