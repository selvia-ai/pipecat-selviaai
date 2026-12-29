#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The avatar in your LiveKit room.

It publishes its own picture and sound there: sharp, and without passing through the bot.
"""

import asyncio
import json
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from pipecat_selviaai.errors import SelviaAIError
from pipecat_selviaai.link import AvatarLink, LinkCallbacks

_AUDIO_TOPIC = "lk.audio_stream"
_WORDS_TOPIC = "selvia.speech"
_CLEAR, _STARTED, _FINISHED = "lk.clear_buffer", "lk.playback_started", "lk.playback_finished"
_JOIN_TIMEOUT = 15.0
_CUT_SECS = 2.0


@dataclass
class LiveKitRoom:
    """The LiveKit room the avatar joins.

    Parameters:
        transport: The bot's own ``LiveKitTransport``, already in that room.
        room_name: The room's name.
        url: Your LiveKit server; ``LIVEKIT_URL`` if not given.
        api_key: Your LiveKit API key; ``LIVEKIT_API_KEY`` if not given. It signs the avatar's
            token here and is not sent anywhere.
        api_secret: Your LiveKit API secret; ``LIVEKIT_API_SECRET`` if not given.
        participant_identity: The avatar's identity in the room.
        participant_name: The avatar's display name in the room.
    """

    transport: Any
    room_name: str
    url: str = field(default_factory=lambda: os.getenv("LIVEKIT_URL", ""))
    api_key: str = field(default_factory=lambda: os.getenv("LIVEKIT_API_KEY", ""), repr=False)
    api_secret: str = field(default_factory=lambda: os.getenv("LIVEKIT_API_SECRET", ""), repr=False)
    participant_identity: str = "selviaai-avatar"
    participant_name: str = "Avatar"

    def __post_init__(self):
        """Check that everything is there."""
        missing = [n for n in ("room_name", "url", "api_key", "api_secret") if not getattr(self, n)]
        if missing:
            raise SelviaAIError(f"LiveKitRoom needs {', '.join(missing)}")


class RoomLink(AvatarLink):
    """Speech as a LiveKit data stream to the avatar, which plays it into the room."""

    def __init__(self, where: LiveKitRoom, callbacks: LinkCallbacks, *, rate: int):
        """Initialize the link.

        Args:
            where: The room.
            callbacks: Who hears the news.
            rate: Sample rate of the speech.
        """
        self._where = where
        self._rate = rate
        self._callbacks = callbacks
        self._room: Any = None
        self._writer: Any = None
        self._writer_for: str | None = None
        self._streams: dict[str, str] = {}  # utterance -> the name LiveKit gave its stream
        self._waiting: deque[str] = deque()  # utterances without their "finished", in order
        self._cut = 0  # interrupted utterances whose "finished" may still come ...
        self._cut_until = 0.0  # ... until then
        self._clearing: asyncio.Task | None = None
        self._tasks: set[asyncio.Task] = set()
        self._closing = False

    def credentials(self) -> dict:
        """The room as the API wants it, with a token for the avatar only."""
        from livekit import api

        w = self._where
        client = getattr(w.transport, "_client", None)
        try:
            self._room = client.room
        except Exception as e:
            raise SelviaAIError("LiveKitRoom.transport must be a running LiveKitTransport") from e
        bot = self._room.local_participant.identity
        grants = api.VideoGrants(
            room_join=True, room=w.room_name, can_publish=True, can_subscribe=True
        )
        token = (
            api.AccessToken(w.api_key, w.api_secret)
            .with_identity(w.participant_identity)
            .with_name(w.participant_name)
            .with_kind("agent")
            .with_grants(grants)
            # the avatar speaks for the bot, and takes speech from nobody else
            .with_attributes({"lk.publish_on_behalf": bot})
        )
        # What the avatar says must not come back to the bot as a visitor's voice.
        w.transport.add_event_handler("on_audio_track_subscribed", self._on_audio_track)
        self._room.on("participant_disconnected", self._on_left)
        self._room.local_participant.register_rpc_method(_STARTED, self._on_started)
        self._room.local_participant.register_rpc_method(_FINISHED, self._on_finished)
        return {"url": w.url, "token": token.to_jwt()}

    async def connect(self, session: dict):
        """See :meth:`AvatarLink.connect`."""
        from livekit import rtc

        identity = self._where.participant_identity
        try:
            async with asyncio.timeout(_JOIN_TIMEOUT):
                while not (
                    (avatar := self._room.remote_participants.get(identity))
                    and any(
                        p.kind == rtc.TrackKind.KIND_VIDEO
                        for p in avatar.track_publications.values()
                    )
                ):
                    await asyncio.sleep(0.05)
        except TimeoutError:
            raise SelviaAIError("the avatar did not appear in the room", code="no_media") from None
        # the bot needs neither her voice, which it would take for a visitor's, nor her picture
        await self._where.transport.mute_participant(identity)
        for publication in avatar.track_publications.values():
            if publication.kind == rtc.TrackKind.KIND_VIDEO:
                publication.set_subscribed(False)

    async def close(self):
        """See :meth:`AvatarLink.close`."""
        self._closing = True
        if self._room:
            self._room.off("participant_disconnected", self._on_left)
        for task in list(self._tasks):
            task.cancel()

    async def speak(self, utterance: str, pcm: bytes):
        """See :meth:`AvatarLink.speak`."""
        if self._clearing:
            await asyncio.shield(self._clearing)
        if self._writer_for != utterance:
            self._writer_for = utterance
            self._waiting.append(utterance)
            self._writer = await self._room.local_participant.stream_bytes(
                name=f"AUDIO_{uuid.uuid4().hex[:12]}",
                topic=_AUDIO_TOPIC,
                destination_identities=[self._where.participant_identity],
                attributes={"sample_rate": str(self._rate), "num_channels": "1"},
            )
            self._streams[utterance] = self._writer.info.stream_id
        await self._writer.write(pcm)

    async def end(self, utterance: str):
        """See :meth:`AvatarLink.end`."""
        if self._writer and self._writer_for == utterance:
            writer, self._writer, self._writer_for = self._writer, None, None
            await writer.aclose()

    async def interrupt(self):
        """See :meth:`AvatarLink.interrupt`."""
        writer, self._writer, self._writer_for = self._writer, None, None
        self._cut, self._cut_until = len(self._waiting), time.monotonic() + _CUT_SECS
        self._waiting.clear()
        self._streams.clear()

        async def clear():
            try:
                if writer:
                    await writer.aclose()
                await self._room.local_participant.perform_rpc(
                    destination_identity=self._where.participant_identity,
                    method=_CLEAR,
                    payload="",
                )
            except Exception as e:
                if not self._closing:
                    logger.warning(f"Selvia AI: could not interrupt the avatar: {e}")

        self._clearing = self._spawn(clear())

    async def describe(self, utterance: str, *, text: str = "", words: list | None = None):
        """See :meth:`AvatarLink.describe`."""
        if stream := self._streams.get(utterance):
            await self._note(segment=stream, text=text, words=words or [])

    async def cue(self, expression: str, *, intensity: float, utterance=None, at=None):
        """See :meth:`AvatarLink.cue`."""
        cue = {"name": expression, "intensity": intensity} | ({"at": at} if at is not None else {})
        stream = self._streams.get(utterance or "")
        await self._note(cue=cue, **({"segment": stream} if stream else {}))

    async def listen(self, listening: bool):
        """See :meth:`AvatarLink.listen`. Nothing to send: LiveKit tells the avatar who is speaking.

        The avatar subscribes to nobody's audio or video in the room.
        """

    async def _note(self, **note):
        try:
            await self._room.local_participant.publish_data(
                json.dumps(note, ensure_ascii=False),
                reliable=True,
                destination_identities=[self._where.participant_identity],
                topic=_WORDS_TOPIC,
            )
        except Exception as e:  # the avatar still speaks, only with less expression
            logger.debug(f"Selvia AI: could not send the avatar its words: {e}")

    def _spawn(self, work) -> asyncio.Task:
        task = asyncio.create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _still_cutting(self) -> bool:
        return self._cut > 0 and time.monotonic() < self._cut_until

    async def _on_audio_track(self, transport, participant_id: str):
        if participant_id == self._where.participant_identity:
            await transport.mute_participant(participant_id)

    def _on_left(self, participant):
        if participant.identity == self._where.participant_identity and not self._closing:
            self._spawn(self._callbacks.on_lost("the avatar has left the room"))

    async def _on_started(self, call) -> str:
        if call.caller_identity != self._where.participant_identity:
            return "reject"
        if self._waiting and not self._still_cutting():
            self._spawn(self._callbacks.on_started(self._waiting[0]))
        return "ok"

    async def _on_finished(self, call) -> str:
        if call.caller_identity != self._where.participant_identity:
            return "reject"
        # the reports carry no names: those of a cut come first, and say so
        if json.loads(call.payload).get("interrupted") and self._still_cutting():
            self._cut -= 1
        elif self._waiting:
            self._cut = 0
            utterance = self._waiting.popleft()
            self._streams.pop(utterance, None)
            self._spawn(self._callbacks.on_finished(utterance))
        return "ok"
