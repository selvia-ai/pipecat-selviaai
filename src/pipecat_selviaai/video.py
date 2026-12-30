#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The Pipecat service: takes the bot's voice, gives back a talking avatar."""

import asyncio
import time
import uuid
from collections import deque
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import Any, Literal

import av
import numpy as np
from loguru import logger
from pipecat.audio.utils import create_stream_resampler, is_silence
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputImageRawFrame,
    SpeechOutputAudioRawFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.ai_service import AIService
from pipecat.services.settings import ServiceSettings
from pipecat.utils.text.base_text_aggregator import TextType

from pipecat_selviaai.api import DEFAULT_API_URL, SelviaAIAPI
from pipecat_selviaai.errors import SelviaAIError
from pipecat_selviaai.expressions import Expression, expression_for
from pipecat_selviaai.link import AvatarLink, LinkCallbacks
from pipecat_selviaai.room import LiveKitRoom, RoomLink
from pipecat_selviaai.stream import StreamLink

_SPEECH_RATES = (16000, 22050, 24000, 44100, 48000)
_LAG = 0.5  # seconds from the bot's voice to the avatar's
_TAIL = (0.3, 0.8)  # her last sound arrives this long after the news that she is done
_PICTURES_BACK = 3  # her sound takes 0.1 s longer through the bot than her picture (30 a second)
_NOT_SAID = 5.0  # an utterance she has not begun this long after its time is given up
_NO_MORE_SOUND = 3.0  # an utterance without an end is over after this silence, as in Pipecat
_PATIENCE = 8.0  # the bot starts talking by itself if the avatar takes longer than this
_START_CANCEL = 10.0


@dataclass
class _Utterance:
    """Something the avatar says without a break.

    Parameters:
        id: Our name for it.
        context_id: The TTS context it came from.
        begins: When its first sound is due in the bot's own time (pipeline clock, ns).
        seconds: Sound sent so far.
        started: The avatar has begun it.
        finished_at: When the avatar was done with it.
        heard: The visitor hears it.
        delivery: The delivery its words have at the moment.
    """

    context_id: str | None
    begins: int
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    seconds: float = 0.0
    started: bool = False
    finished_at: float | None = None
    heard: bool = False
    delivery: list[str] | None = None


class SelviaAIVideoService(AIService):
    """A realistic 3D avatar that speaks for the bot.

    Place it between the TTS service and ``transport.output()``.
    The bot keeps its own ears, brain and voice. The avatar speaks that voice with matching lips,
    face and gestures, and stops at once when interrupted.

    The picture comes back through the bot and goes out through any Pipecat transport. With
    ``livekit_room`` the avatar joins your LiveKit room itself instead: sharper, and the bot has no
    video to carry.

    If the avatar can't start, or leaves, the bot goes on with its own voice. The error is reported
    as permanent, so ``ProcessorUnusablePolicy`` decides whether the pipeline should end instead.

    Event handlers available:

    - on_avatar_ready: The avatar is there and speaks from now on.
    - on_avatar_left: The avatar is gone; called with the reason.

    Example::

        avatar = SelviaAIVideoService(api_key=os.environ["SELVIAAI_API_KEY"], agent_id=7)

        @avatar.event_handler("on_avatar_left")
        async def on_avatar_left(service, reason):
            ...
    """

    def __init__(
        self,
        *,
        api_key: str,
        agent_id: int,
        avatar_id: str | None = None,
        look: dict[str, Any] | None = None,
        width: int = 960,
        height: int = 540,
        livekit_room: LiveKitRoom | None = None,
        external_user_id: str | None = None,
        external_session_id: str | None = None,
        api_url: str = DEFAULT_API_URL,
        **kwargs,
    ):
        """Initialize the avatar.

        Args:
            api_key: Your Selvia AI API key.
            agent_id: The avatar in your account whose face and look are used.
            avatar_id: Another face for this conversation.
            look: Changes to the look for this conversation, e.g. ``{"backdrop": "cafe"}``.
            width: Width of the pictures sent to the transport. Use the same size for
                ``video_out_width``. The avatar is filmed in 1280x720.
            height: Height of the pictures, ``video_out_height``.
            livekit_room: Send the avatar straight into this LiveKit room.
            external_user_id: Your id for the visitor, kept with the session.
            external_session_id: Your id for the conversation, kept with the session.
            api_url: The Selvia AI API.
            **kwargs: Arguments of :class:`~pipecat.services.ai_service.AIService`.
        """
        super().__init__(settings=ServiceSettings(model=None), **kwargs)
        self._api = SelviaAIAPI(api_key=api_key, api_url=api_url)
        self._request: dict[str, Any] = {"agent_id": agent_id, "mode": "render"}
        for name, value in (
            ("avatar_id", avatar_id),
            ("look", look),
            ("external_user_id", external_user_id),
            ("external_session_id", external_session_id),
        ):
            if value is not None:
                self._request[name] = value
        self._size = (width, height)
        self._where = livekit_room
        self._pictures: deque[av.VideoFrame] = deque()

        self._session_id: str | None = None
        self._link: AvatarLink | None = None
        self._visitor_speaks = False
        self._start_task: asyncio.Task | None = None
        self._settled = asyncio.Event()  # it is known who speaks: the avatar or the bot itself
        self._closed = asyncio.Event()

        self._rate = 24000
        self._resampler = create_stream_resampler()
        self._utterance: _Utterance | None = None  # gets the bot's voice at the moment
        self._saying: deque[_Utterance] = deque()  # with the avatar, not said to the end yet
        self._all_said = asyncio.Event()
        self._own_voice = False  # the current sound goes past the avatar
        self._due_until = 0  # when the voice so far ends in the bot's own time (ns)
        self._shift = 0  # how much later the avatar says it (ns)
        self._text = ""
        self._no_more_sound: asyncio.TimerHandle | None = None
        self._timers: set[asyncio.Task] = set()
        self._leaving: asyncio.Task | None = None

        self._register_event_handler("on_avatar_ready")
        self._register_event_handler("on_avatar_left")

    def can_generate_metrics(self) -> bool:
        """Whether the service reports metrics: the time to the avatar's first sound."""
        return True

    @property
    def session_id(self) -> str | None:
        """The Selvia AI session, once started."""
        return self._session_id

    async def set_expression(self, expression: Expression, *, intensity: float = 0.6):
        """Let the avatar show an expression now. It chooses fitting ones by itself.

        Args:
            expression: One of ``EXPRESSIONS``.
            intensity: 0 to 1.
        """
        if self._link:
            await self._link.cue(expression, intensity=intensity)

    async def set_stage(
        self,
        *,
        camera: Literal["far", "mid", "close", "auto"] | None = None,
        backdrop: str | None = None,
    ):
        """Cut the camera or change the backdrop now.

        Args:
            camera: The shot; ``auto`` gives the camera back to the avatar.
            backdrop: The backdrop's name, as in the catalog.
        """
        if not self._session_id:
            raise SelviaAIError("the avatar has not started")
        change = {"camera": camera, "backdrop": backdrop}
        await self._api.change_stage(
            self._session_id, {k: v for k, v in change.items() if v is not None}
        )

    # -- start and end --

    async def start(self, frame: StartFrame):
        """Start the avatar beside the pipeline, so the bot can already think.

        Args:
            frame: The start frame.
        """
        await super().start(frame)
        if frame.audio_out_sample_rate in _SPEECH_RATES:
            self._rate = frame.audio_out_sample_rate
        self._start_task = self.create_task(self._start_avatar(), "start_avatar")
        self._later(self._wait_no_longer(), _PATIENCE)

    async def stop(self, frame: EndFrame):
        """Let the avatar finish what it is saying.

        Args:
            frame: The end frame.
        """
        await super().stop(frame)
        await self._end_utterance()
        if self._saying:
            left = (self._due_until + self._shift - self.get_clock().get_time()) / 1e9
            try:
                await asyncio.wait_for(self._all_said.wait(), max(left, 0) + 2.0)
            except TimeoutError:
                logger.debug(f"{self}: the avatar did not finish in time")

    async def cleanup(self):
        """End the avatar session, and with it its billing."""
        await super().cleanup()
        self._closed.set()
        self._stop_waiting_for_sound()
        for task in list(self._timers):
            await self.cancel_task(task)
        start = self._start_task
        if start and not start.done():
            if not self._session_id:  # let the answer come, or the session would go on without us
                await asyncio.wait({start}, timeout=_START_CANCEL)
            if not start.done():
                await self.cancel_task(start)
        if self._leaving:
            await asyncio.wait({self._leaving}, timeout=_START_CANCEL)
        link, self._link = self._link, None
        await self._hang_up(link)

    async def _start_avatar(self):
        link: AvatarLink | None = None
        try:
            news = LinkCallbacks(
                on_started=self._on_started,
                on_finished=self._on_finished,
                on_dropped=self._on_dropped,
                on_lost=self._on_lost,
            )
            request = dict(self._request)
            if self._where:
                link = RoomLink(self._where, news, rate=self._rate)
                request["livekit"] = link.credentials()
            else:
                link = StreamLink(
                    news, rate=self._rate, on_picture=self._on_picture, on_sound=self._on_sound
                )
            # an avatar that has to be started first takes a minute or two: speak without it
            session = await self._api.start_session(
                request, closed=self._closed, on_waiting=self._settled.set
            )
            self._session_id = session["session_id"]
            if self._closed.is_set():
                return
            await link.connect(session)
            self._link = link
            if self._visitor_speaks:
                await link.listen(True)
            logger.info(f"{self}: the avatar is ready (session {self._session_id})")
            await self._call_event_handler("on_avatar_ready")
        except asyncio.CancelledError:
            await self._hang_up(link)
            raise
        except Exception as e:
            await self._hang_up(link)
            if not self._closed.is_set():
                await self.push_error(
                    f"the Selvia AI avatar could not start, the bot goes on without it: {e}",
                    exception=e,
                    force_treat_as_permanent=True,
                )
        finally:
            self._settled.set()

    async def _wait_no_longer(self):
        self._settled.set()

    async def _hang_up(self, link: AvatarLink | None):
        if link:
            await link.close()
        session, self._session_id = self._session_id, None
        if session:
            try:
                await self._api.stop_session(session)
            except SelviaAIError as e:
                logger.warning(f"{self}: could not end session {session}, it ends by itself: {e}")

    # -- the bot's voice --

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Hand the bot's voice to the avatar and let everything else pass.

        Args:
            frame: The frame.
            direction: Where it goes.
        """
        await super().process_frame(frame, direction)
        if direction == FrameDirection.UPSTREAM:
            if isinstance(frame, BotStartedSpeakingFrame):
                await self.stop_ttfb_metrics()
        elif isinstance(frame, (TTSAudioRawFrame, SpeechOutputAudioRawFrame)):
            if await self._say(frame):
                return
        elif isinstance(frame, TTSStoppedFrame):
            if self._own_voice:  # these words are not for the avatar's face any more
                self._own_voice, self._text = False, ""
            if self._utterance:  # follows when the avatar is done
                return await self._end_utterance()
        elif isinstance(frame, TTSStartedFrame):
            await self.start_ttfb_metrics()
        elif isinstance(frame, AggregatedTextFrame):
            await self._read_along(frame)
        elif isinstance(frame, InterruptionFrame):
            await self._interrupt()
        elif isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame)):
            self._visitor_speaks = isinstance(frame, UserStartedSpeakingFrame)
            if self._link:
                await self._link.listen(self._visitor_speaks)
        if frame.pts and self._saying and direction == FrameDirection.DOWNSTREAM:
            frame.pts += self._shift  # words count as said when the avatar says them
        await self.push_frame(frame, direction)

    async def _say(self, frame: OutputAudioRawFrame) -> bool:
        """Give the avatar a piece of the bot's voice; False if the bot has to say it itself."""
        arrived = self.get_clock().get_time()
        await self._settled.wait()
        now = self.get_clock().get_time()
        self._wait_for_sound()
        seconds = len(frame.audio) / (2 * frame.num_channels * frame.sample_rate)
        if not self._utterance and not self._own_voice:
            # a voice that is still to be heard ends first: the two must not talk at once
            up = self._link and self._link.up
            if not up or (not self._saying and self._due_until > now):
                self._own_voice = True
            else:
                if not self._saying:
                    self._shift = int(_LAG * 1e9) + now - arrived
                    self._due_until = arrived
                self._utterance = _Utterance(
                    getattr(frame, "context_id", None), max(arrived, self._due_until)
                )
                self._saying.append(self._utterance)
                self._all_said.clear()
                if len(self._saying) == 1:
                    self._expect(self._utterance)
        utterance = self._utterance
        self._due_until = max(arrived, self._due_until) + int(seconds * 1e9)
        if not utterance or not self._link:
            return False
        utterance.seconds += seconds
        pcm = await self._resampler.resample(_mono(frame), frame.sample_rate, self._rate)
        if pcm:
            await self._link.speak(utterance.id, pcm)
            await self._send_text(utterance)
        return True

    async def _end_utterance(self):
        self._stop_waiting_for_sound()
        self._own_voice = False
        utterance, self._utterance = self._utterance, None
        if utterance and self._link:
            await self._send_text(utterance)
            await self._link.end(utterance.id)

    async def _interrupt(self):
        self._stop_waiting_for_sound()
        self._utterance, self._own_voice, self._text, self._due_until = None, False, "", 0
        said, self._saying = self._saying, deque()
        self._all_said.set()
        if said and self._link:
            await self._link.interrupt()
            if self._where and said[0].heard:
                await self.broadcast_frame(BotStoppedSpeakingFrame)

    def _wait_for_sound(self):
        self._stop_waiting_for_sound()
        self._no_more_sound = asyncio.get_running_loop().call_later(
            _NO_MORE_SOUND, lambda: self._later(self._end_utterance(), 0)
        )

    def _stop_waiting_for_sound(self):
        if self._no_more_sound:
            self._no_more_sound.cancel()
            self._no_more_sound = None

    # -- the words --

    async def _read_along(self, frame: AggregatedTextFrame):
        """What the voice says, for the avatar's face."""
        if not isinstance(frame, TTSTextFrame):
            if frame.will_be_spoken:
                self._add_text(frame)
            return
        if frame.text_type != TextType.WORD:
            if frame.segment_id is None:  # not a part of what was announced before
                self._add_text(frame)
            return
        utterance = self._utterance or (self._saying[-1] if self._saying else None)
        if not utterance or not self._link or not frame.pts:
            return
        at = round(max(0.0, (frame.pts - utterance.begins) / 1e9), 3)
        await self._link.describe(utterance.id, words=[[frame.text, at]])
        delivery = getattr(frame, "delivery", None)  # newer than Pipecat 1.13
        if delivery is not None and delivery != utterance.delivery:
            utterance.delivery = delivery
            if expression := expression_for(delivery):
                await self._link.cue(expression, intensity=0.6, utterance=utterance.id, at=at)

    def _add_text(self, frame: AggregatedTextFrame):
        self._text += frame.text if frame.includes_inter_frame_spaces else f"{frame.text} "

    async def _send_text(self, utterance: _Utterance):
        text, self._text = self._text, ""
        if text.strip() and self._link:
            await self._link.describe(utterance.id, text=text)

    # -- the avatar --

    async def _on_picture(self, frame: av.VideoFrame):
        self._pictures.append(frame)
        if len(self._pictures) <= _PICTURES_BACK:
            return
        loop = asyncio.get_running_loop()
        image = await loop.run_in_executor(None, _rgb, self._pictures.popleft(), *self._size)
        if self._link:
            await self.push_frame(OutputImageRawFrame(image=image, size=self._size, format="RGB"))

    async def _on_sound(self, frame: av.AudioFrame):
        """Her sound, from the first to the last one of an utterance; silence is left out."""
        if not self._saying:
            return
        utterance = self._saying[0]
        samples = frame.to_ndarray().reshape(-1, frame.layout.nb_channels)
        pcm = samples.mean(axis=1).astype("<i2").tobytes()
        quiet = is_silence(pcm)
        if not utterance.heard:
            if quiet or not utterance.started:
                return
            utterance.heard = True
        await self._push_sound(utterance, pcm, frame.sample_rate)
        if utterance.finished_at and quiet and time.monotonic() - utterance.finished_at > _TAIL[0]:
            await self._over(utterance)

    async def _push_sound(self, utterance: _Utterance, pcm: bytes, rate: int):
        # as a TTS frame the transport takes it for speech until TTSStoppedFrame, pauses included
        await self.push_frame(
            TTSAudioRawFrame(
                audio=pcm, sample_rate=rate, num_channels=1, context_id=utterance.context_id
            )
        )

    def _find(self, utterance_id: str) -> _Utterance | None:
        return next((u for u in self._saying if u.id == utterance_id), None)

    async def _on_started(self, utterance_id: str):
        if utterance := self._find(utterance_id):
            utterance.started = True
            if self._where:  # her sound doesn't pass the bot's transport, so we say it
                utterance.heard = True
                await self.stop_ttfb_metrics()
                await self.broadcast_frame(BotStartedSpeakingFrame)

    async def _on_finished(self, utterance_id: str):
        if utterance := self._find(utterance_id):
            utterance.finished_at = time.monotonic()
            if self._where:
                await self._over(utterance)
            else:  # _on_sound() mostly sees the end of the sound before that
                self._later(self._over(utterance), _TAIL[1])

    def _later(self, work: Coroutine, seconds: float):
        async def wait():
            try:
                await asyncio.sleep(seconds)
            except asyncio.CancelledError:
                work.close()
                raise
            await work

        task = self.create_task(wait(), "later")
        self._timers.add(task)
        task.add_done_callback(self._timers.discard)

    async def _over(self, utterance: _Utterance):
        """The visitor has heard it."""
        if utterance not in self._saying:
            return
        self._saying.remove(utterance)
        if not self._where:
            if not utterance.heard:  # others wait for the bot to speak and stop
                await self._push_sound(utterance, bytes(960), 24000)
            await self.push_frame(TTSStoppedFrame(context_id=utterance.context_id))
        elif utterance.heard:
            await self.broadcast_frame(BotStoppedSpeakingFrame)
        if self._saying:
            self._expect(self._saying[0])
        else:
            self._all_said.set()

    def _expect(self, utterance: _Utterance):
        """It is this one's turn: if the avatar does not begin it, nothing after it would be heard."""
        if not self._where:
            due = (utterance.begins + self._shift - self.get_clock().get_time()) / 1e9
            self._later(self._must_have_begun(utterance), max(due, 0) + _NOT_SAID)

    async def _must_have_begun(self, utterance: _Utterance):
        if utterance.started or not self._saying or self._saying[0] is not utterance:
            return
        logger.warning(f"{self}: the avatar did not say what it was given")
        if self._utterance is utterance:  # the bot says the rest itself
            self._utterance, self._own_voice = None, True
        if self._link:
            await self._link.end(utterance.id)
        await self._over(utterance)

    async def _on_dropped(self):
        """Until the connection is back, the bot speaks with its own voice."""
        logger.warning(f"{self}: the connection to the avatar broke, connecting again")
        self._utterance = None
        if not self._saying:
            return
        self._due_until = 0
        if self._link:  # it must not say that later
            await self._link.interrupt()
        for utterance in list(self._saying):
            await self._over(utterance)

    async def _on_lost(self, reason: str):
        link, self._link = self._link, None
        if not link or self._closed.is_set():
            return
        # not in here: the connection that brought the news is about to be closed
        self._leaving = self.create_task(self._leave(link, reason), "leave")

    async def _leave(self, link: AvatarLink, reason: str):
        self._utterance = None
        for utterance in list(self._saying):
            await self._over(utterance)
        try:
            session = await self._api.get_session(self._session_id or "")
            reason = session.get("end_reason") or reason
        except SelviaAIError as e:
            logger.debug(f"{self}: could not ask why the avatar left: {e}")
        await self._hang_up(link)
        if not self._where:  # rather nothing than a frozen face
            width, height = self._size
            await self.push_frame(
                OutputImageRawFrame(image=bytes(width * height * 3), size=self._size, format="RGB")
            )
        await self._call_event_handler("on_avatar_left", reason)
        await self.push_error(
            f"the Selvia AI avatar has left ({reason}), the bot goes on without it",
            force_treat_as_permanent=True,
        )


def _mono(frame: OutputAudioRawFrame) -> bytes:
    if frame.num_channels == 1:
        return frame.audio
    samples = np.frombuffer(frame.audio, "<i2").reshape(-1, frame.num_channels)
    return samples.mean(axis=1).astype("<i2").tobytes()


def _rgb(frame: av.VideoFrame, width: int, height: int) -> bytes:
    return frame.reformat(width=width, height=height, format="rgb24").to_ndarray().tobytes()
