#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The avatar through the bot: speech goes out on one socket, picture and sound come back by WebRTC."""

import asyncio
import base64
import json
import time
from collections.abc import Awaitable, Callable
from urllib.parse import parse_qs, urlsplit

import av
import websockets
from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from aiortc.sdp import candidate_from_sdp
from loguru import logger

from pipecat_selviaai.errors import SelviaAIError
from pipecat_selviaai.link import AvatarLink, LinkCallbacks

_CONNECT_TIMEOUT = 15.0
_RETRY_SECS = 0.5
_GIVE_UP_SECS = 20.0  # a connection that is not back after this will not come back
_NO_PICTURE_SECS = 5.0  # pictures always flow, also when she is silent
_PING = {"ping_interval": 5, "ping_timeout": 10}  # find out soon that the other side is gone
_MAX_PIECE = 480_000  # bytes of speech in one message; the avatar takes 1 MB
_SESSION_OVER = (4001, 4002, 4003)  # ended, replaced, token no longer valid


class SpeechSocket:
    """The bot's speech and the avatar's answers to it, as JSON messages."""

    def __init__(self, url: str, callbacks: LinkCallbacks, *, rate: int):
        """Initialize the socket.

        Args:
            url: ``ws_url`` of the session.
            callbacks: Who hears the news.
            rate: Sample rate of the speech.
        """
        self._url = f"{url}{'&' if '?' in url else '?'}sample_rate={rate}"
        self._callbacks = callbacks
        self._ws: websockets.ClientConnection | None = None
        self._ready = asyncio.Event()
        self._open: str | None = None  # the utterance that is getting sound
        self._closing = False

    @property
    def ready(self) -> bool:
        """Whether the avatar takes speech now."""
        return self._ready.is_set()

    async def wait_ready(self):
        """Wait until the avatar takes speech."""
        await self._ready.wait()

    async def run(self):
        """Stay connected until the session is over."""
        while not self._closing:
            code = None
            try:
                async with websockets.connect(self._url, max_size=None, **_PING) as self._ws:
                    async for raw in self._ws:
                        if isinstance(raw, str):
                            await self._on_message(json.loads(raw))
                    code = self._ws.close_code
            except websockets.ConnectionClosed as e:
                code = e.rcvd.code if e.rcvd else None
            except (OSError, TimeoutError, websockets.WebSocketException) as e:
                logger.debug(f"Selvia AI: speech socket: {type(e).__name__}")
            was_ready, self._open = self._ready.is_set(), None
            self._ready.clear()
            if self._closing:
                return
            if code in _SESSION_OVER:
                return await self._callbacks.on_lost("the session has ended")
            if was_ready:
                await self._callbacks.on_dropped()
            await asyncio.sleep(_RETRY_SECS)

    async def close(self):
        """Close the socket."""
        self._closing = True
        if self._ws:
            await self._ws.close()

    async def speak(self, utterance: str, pcm: bytes):
        """See :meth:`AvatarLink.speak`."""
        for i in range(0, len(pcm), _MAX_PIECE):
            piece = pcm[i : i + _MAX_PIECE]
            if self._open == utterance:
                await self._send(piece)
            else:
                self._open = utterance
                audio = base64.b64encode(piece).decode()
                await self.send(type="agent.speak", event_id=utterance, audio=audio)

    async def end(self, utterance: str):
        """See :meth:`AvatarLink.end`."""
        if self._open == utterance:
            self._open = None
            await self.send(type="agent.speak_end")

    async def interrupt(self):
        """See :meth:`AvatarLink.interrupt`."""
        self._open = None
        await self.send(type="agent.interrupt")

    async def send(self, **message):
        """Send one message, if there is a connection.

        Args:
            **message: Its fields.
        """
        await self._send(json.dumps(message, ensure_ascii=False))

    async def _send(self, data: str | bytes):
        if self._ws and self._ready.is_set():
            try:
                await self._ws.send(data)
            except websockets.ConnectionClosed:
                pass  # run() sees it too

    async def _on_message(self, message: dict):
        kind, utterance = message.get("type"), message.get("source_event_id") or ""
        if kind == "session.state_updated":
            self._ready.set()
        elif kind == "agent.speak_started":
            await self._callbacks.on_started(utterance)
        elif kind in ("agent.speak_ended", "agent.speak_interrupted"):
            await self._callbacks.on_finished(utterance)
        elif kind == "warning":
            logger.warning(
                "Selvia AI: the bot's voice arrives slower than it is spoken, so the avatar stutters"
            )
        elif kind == "error":
            logger.warning(f"Selvia AI: {(message.get('error') or {}).get('message')}")


class Viewer:
    """Receives the avatar's picture and sound the way a browser does."""

    def __init__(
        self,
        player_url: str,
        *,
        ice_servers: list[dict],
        on_picture: Callable[[av.VideoFrame], Awaitable[None]],
        on_sound: Callable[[av.AudioFrame], Awaitable[None]],
        on_dropped: Callable[[], Awaitable[None]],
        on_lost: Callable[[str], Awaitable[None]],
    ):
        """Initialize the viewer.

        Args:
            player_url: ``player_url`` of the session.
            ice_servers: Relays for a bot that can't be reached directly, e.g. behind a NAT gateway.
            on_picture: Gets every video frame.
            on_sound: Gets every audio frame, silence included.
            on_dropped: Told when picture and sound stopped; they are being restored.
            on_lost: Told when the session is over.
        """
        page = urlsplit(player_url)
        sid = parse_qs(page.query).get("sid", [""])[0]
        self._url = f"{'wss' if page.scheme == 'https' else 'ws'}://{page.netloc}/?sid={sid}"
        self._on_picture, self._on_sound = on_picture, on_sound
        self._on_dropped, self._on_lost = on_dropped, on_lost
        self._seen = asyncio.Event()
        self._pc: RTCPeerConnection | None = None
        self._ws: websockets.ClientConnection | None = None
        self._relays = ice_servers
        self._ice: RTCConfiguration | None = None
        self._tasks: set[asyncio.Future] = set()
        self._closing = False

    @property
    def seen(self) -> bool:
        """Whether picture and sound arrive now."""
        return self._seen.is_set()

    async def wait_seen(self):
        """Wait for the first picture."""
        await self._seen.wait()

    async def run(self):
        """Stay connected until the session is over."""
        while not self._closing:
            code, reason = None, ""
            try:
                async with websockets.connect(self._url, max_size=None, **_PING) as self._ws:
                    async for raw in self._ws:
                        await self._on_message(json.loads(raw))
                    code, reason = self._ws.close_code, self._ws.close_reason or ""
            except websockets.ConnectionClosed as e:
                code, reason = (e.rcvd.code, e.rcvd.reason) if e.rcvd else (None, "")
            except (OSError, TimeoutError, websockets.WebSocketException) as e:
                logger.debug(f"Selvia AI: signalling: {type(e).__name__}")
            was_seen = self._seen.is_set()
            self._seen.clear()
            await self._hang_up()
            if self._closing:
                return
            if code == 1001 and reason.startswith("session"):
                return await self._on_lost("the session has ended")
            if was_seen:
                await self._on_dropped()
            await asyncio.sleep(_RETRY_SECS)

    async def close(self):
        """Stop watching."""
        self._closing = True
        if self._ws:
            await self._ws.close()
        await self._hang_up()

    async def _hang_up(self):
        pc, self._pc = self._pc, None
        if pc:
            await pc.close()
        for task in list(self._tasks):
            task.cancel()

    def _soon(self, work):
        task = asyncio.ensure_future(work)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _ask(self, delay: float = 0.0):
        await asyncio.sleep(delay)
        if self._ws:
            await self._ws.send('{"type": "listStreamers"}')

    async def _on_message(self, message: dict):
        kind = message.get("type")
        if kind == "config":
            servers = (message.get("peerConnectionOptions") or {}).get("iceServers") or []
            servers = [*self._relays, *servers]
            servers = [
                RTCIceServer(s["urls"], username=s.get("username"), credential=s.get("credential"))
                for s in servers
                if s.get("urls")
            ]
            self._ice = RTCConfiguration(iceServers=servers) if servers else None
            await self._ask()
        elif kind == "streamerList":
            if message.get("ids"):
                await self._ws.send(
                    json.dumps({"type": "subscribe", "streamerId": message["ids"][0]})
                )
            else:  # the avatar is still starting
                self._soon(self._ask(0.5))
        elif kind == "offer":
            await self._answer(message["sdp"])
        elif kind == "iceCandidate" and self._pc:
            candidate = message.get("candidate") or {}
            if candidate.get("candidate"):
                ice = candidate_from_sdp(candidate["candidate"].split(":", 1)[1])
                ice.sdpMid = candidate.get("sdpMid")
                ice.sdpMLineIndex = candidate.get("sdpMLineIndex")
                await self._pc.addIceCandidate(ice)

    async def _answer(self, sdp: str):
        before, self._pc = self._pc, None
        if before:
            await before.close()
        self._pc = pc = RTCPeerConnection(self._ice)
        pc.on("track", lambda track: self._soon(self._read(pc, track)))

        @pc.on("connectionstatechange")
        async def changed():
            if pc.connectionState == "failed":
                await self._again(pc)

        await pc.setRemoteDescription(RTCSessionDescription(sdp, "offer"))
        await pc.setLocalDescription(await pc.createAnswer())
        await self._ws.send(json.dumps({"type": "answer", "sdp": pc.localDescription.sdp}))

    async def _again(self, pc: RTCPeerConnection):
        """Connect once more, unless that has happened already."""
        if pc is self._pc and self._ws:
            logger.warning("Selvia AI: no connection for the avatar's picture, trying again")
            await self._ws.close()

    async def _read(self, pc: RTCPeerConnection, track):
        video = track.kind == "video"
        hand_on = self._on_picture if video else self._on_sound
        while True:
            try:
                frame = await asyncio.wait_for(track.recv(), _NO_PICTURE_SECS if video else None)
            except (MediaStreamError, TimeoutError):
                return await self._again(pc)
            if video:
                self._seen.set()
            await hand_on(frame)


class StreamLink(AvatarLink):
    """Speech socket and viewer together."""

    def __init__(
        self,
        callbacks: LinkCallbacks,
        *,
        rate: int,
        on_picture: Callable[[av.VideoFrame], Awaitable[None]],
        on_sound: Callable[[av.AudioFrame], Awaitable[None]],
    ):
        """Initialize the link.

        Args:
            callbacks: Who hears the news.
            rate: Sample rate of the speech.
            on_picture: Gets the avatar's video frames.
            on_sound: Gets the avatar's audio frames.
        """
        self._callbacks, self._rate = callbacks, rate
        self._on_picture, self._on_sound = on_picture, on_sound
        self._speech: SpeechSocket | None = None
        self._viewer: Viewer | None = None
        self._runs: list[asyncio.Task] = []

    @property
    def up(self) -> bool:
        """See :meth:`AvatarLink.up`."""
        return bool(self._speech and self._speech.ready and self._viewer and self._viewer.seen)

    async def connect(self, session: dict):
        """See :meth:`AvatarLink.connect`."""
        self._speech = SpeechSocket(session["ws_url"], self._callbacks, rate=self._rate)
        self._viewer = Viewer(
            session["player_url"],
            ice_servers=session.get("ice_servers") or [],
            on_picture=self._on_picture,
            on_sound=self._on_sound,
            on_dropped=self._callbacks.on_dropped,
            on_lost=self._callbacks.on_lost,
        )
        self._runs = [asyncio.create_task(self._speech.run())]
        self._runs.append(asyncio.create_task(self._viewer.run()))
        try:
            async with asyncio.timeout(_CONNECT_TIMEOUT):
                await self._speech.wait_ready()
                await self._viewer.wait_seen()
        except TimeoutError:
            what = "picture" if self._speech.ready else "speech connection"
            raise SelviaAIError(
                f"the avatar's {what} did not come. The bot's machine must be able to open "
                "outgoing WebSocket and UDP (WebRTC) connections",
                code="no_media",
            ) from None
        self._runs.append(asyncio.create_task(self._watch()))

    async def _watch(self):
        """Give up on a connection that does not come back."""
        last = time.monotonic()
        while time.monotonic() - last < _GIVE_UP_SECS:
            await asyncio.sleep(_RETRY_SECS)
            if self.up:
                last = time.monotonic()
        await self._callbacks.on_lost("the connection broke and could not be restored")

    async def close(self):
        """See :meth:`AvatarLink.close`."""
        for part in (self._speech, self._viewer):
            if part:
                await part.close()
        for run in self._runs:
            run.cancel()
        await asyncio.gather(*self._runs, return_exceptions=True)

    async def speak(self, utterance: str, pcm: bytes):
        """See :meth:`AvatarLink.speak`."""
        await self._speech.speak(utterance, pcm)

    async def end(self, utterance: str):
        """See :meth:`AvatarLink.end`."""
        await self._speech.end(utterance)

    async def interrupt(self):
        """See :meth:`AvatarLink.interrupt`."""
        await self._speech.interrupt()

    async def describe(self, utterance: str, *, text: str = "", words: list | None = None):
        """See :meth:`AvatarLink.describe`."""
        await self._speech.send(
            type="agent.text", utterance=utterance, text=text, words=words or []
        )

    async def cue(self, expression: str, *, intensity: float, utterance=None, at=None):
        """See :meth:`AvatarLink.cue`."""
        where = {"utterance": utterance} if utterance else {}
        if at is not None:
            where["at_seconds"] = at
        await self._speech.send(type="agent.cue", cue=expression, intensity=intensity, **where)

    async def listen(self, listening: bool):
        """See :meth:`AvatarLink.listen`."""
        await self._speech.send(type=f"agent.{'start' if listening else 'stop'}_listening")
