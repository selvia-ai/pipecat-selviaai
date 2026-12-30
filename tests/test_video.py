"""The avatar in a real Pipecat pipeline, against a stand-in for Selvia AI."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from box import Box
from pipecat.frames.frames import (
    AggregatedTextFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ErrorFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.utils.text.base_text_aggregator import TextType
from pipecat.workers.runner import WorkerRunner

from pipecat_selviaai import SelviaAIVideoService, stream, video
from pipecat_selviaai.room import RoomLink


def tone(seconds, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    return (6000 * np.sin(2 * np.pi * 300 * t)).astype("<i2").tobytes()


class Out(BaseOutputTransport):
    """A visitor: hears and sees in real time."""

    def __init__(self):
        super().__init__(
            TransportParams(
                audio_out_enabled=True,
                video_out_enabled=True,
                video_out_is_live=True,
                video_out_width=320,
                video_out_height=180,
            )
        )
        self.heard, self.pictures, self.due = [], 0, 0.0

    async def start(self, frame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame):
        seconds = len(frame.audio) / 2 / frame.sample_rate
        now = time.monotonic()
        self.due = max(self.due, now) + seconds
        await asyncio.sleep(self.due - now)
        if np.abs(np.frombuffer(frame.audio, "<i2")).max() > 500:
            self.heard.append((time.monotonic(), seconds))
        return True

    async def write_video_frame(self, frame):
        assert frame.size == (320, 180) and len(frame.image) == 320 * 180 * 3
        self.pictures += 1
        self.last = frame.image
        return True

    def seconds(self):
        return sum(s for _, s in self.heard)


class Ear(FrameProcessor):
    """Writes down which frames pass, and when."""

    def __init__(self, direction):
        super().__init__()
        self.direction, self.seen = direction, []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if direction == self.direction:
            self.seen.append((time.monotonic(), frame))
        await self.push_frame(frame, direction)

    def all(self, *kinds):
        return [f for _, f in self.seen if isinstance(f, kinds)]

    def at(self, kind):
        return [t for t, f in self.seen if isinstance(f, kind)]


@asynccontextmanager
async def bot(box, **options):
    up, out, down = Ear(FrameDirection.UPSTREAM), Out(), Ear(FrameDirection.DOWNSTREAM)
    avatar = SelviaAIVideoService(
        api_key="k", agent_id=1, api_url=box.api_url, width=320, height=180, **options
    )
    ready, left = asyncio.Event(), []

    @avatar.event_handler("on_avatar_ready")
    async def on_ready(service):
        ready.set()

    @avatar.event_handler("on_avatar_left")
    async def on_left(service, reason):
        left.append(reason)

    worker = PipelineWorker(
        Pipeline([up, avatar, out, down]),
        params=PipelineParams(audio_out_sample_rate=24000),
        enable_rtvi=False,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    b = SimpleNamespace(
        up=up, out=out, down=down, avatar=avatar, ready=ready, left=left, worker=worker, run=run
    )
    try:
        yield b
    finally:
        await runner.cancel()
        await asyncio.wait_for(run, 20)


async def say(b, seconds, *, context="c", rate=24000, end=True):
    pcm, step = tone(seconds, rate), rate // 5 * 2
    frames = [TTSStartedFrame(context_id=context)]
    frames += [
        TTSAudioRawFrame(pcm[i : i + step], rate, 1, context_id=context)
        for i in range(0, len(pcm), step)
    ]
    await b.worker.queue_frames(frames + [TTSStoppedFrame(context_id=context)] * end)


async def until(check, seconds=8.0):
    async with asyncio.timeout(seconds):
        while not check():
            await asyncio.sleep(0.01)


async def test_speaks():
    async with Box() as box, bot(box, look={"backdrop": "cafe"}, external_user_id="u") as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        assert box.calls[0][1] == {
            "agent_id": 1,
            "mode": "render",
            "look": {"backdrop": "cafe"},
            "external_user_id": "u",
        }
        sentence = AggregatedTextFrame("Hello there.", TextType.SENTENCE, context_id="c")
        sentence.will_be_spoken = True
        word = TTSTextFrame("there.", TextType.WORD, context_id="c", segment_id=1)
        word.delivery = ["warm"]
        await b.worker.queue_frames([UserStartedSpeakingFrame(), UserStoppedSpeakingFrame()])
        await b.worker.queue_frames([sentence])
        await say(b, 1.0, end=False)
        await until(lambda: box.said("agent.speak"))
        word.pts = b.avatar.get_clock().get_time() + 400_000_000
        was = word.pts
        await b.worker.queue_frames([word, TTSStoppedFrame(context_id="c")])
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))

        assert len(b.up.all(BotStartedSpeakingFrame)) == len(b.up.all(BotStoppedSpeakingFrame)) == 1
        assert 0.9 < b.out.seconds() < 1.15
        assert [f.context_id for f in b.down.all(TTSStoppedFrame)] == ["c"]
        name = box.said("agent.speak")[0]["event_id"]
        texts = box.said("agent.text")
        assert texts[0]["text"].strip() == "Hello there." and texts[0]["utterance"] == name
        assert texts[1]["words"][0][0] == "there." and 0.3 < texts[1]["words"][0][1] < 0.8
        cue = box.said("agent.cue")[0]
        assert cue["cue"] == "warmth" and cue["at_seconds"] == texts[1]["words"][0][1]
        assert word.pts - was >= 500_000_000
        assert box.said("agent.start_listening") and box.said("agent.stop_listening")
        assert b.out.pictures > 20
    assert not box.live and [c[0] for c in box.calls] == ["start", "stop"]


async def test_other_rate_and_pause_inside():
    """44.1 kHz voice, a pause of 0.8 s in it: still one time of speaking."""
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 0.6, rate=44100, end=False)
        gap = TTSAudioRawFrame(bytes(44100 * 8 // 10 * 2), 44100, 1, context_id="c")
        await b.worker.queue_frames([gap])
        await b.worker.queue_frames([TTSAudioRawFrame(tone(0.6, 44100), 44100, 1, context_id="c")])
        await b.worker.queue_frames([TTSStoppedFrame(context_id="c")])
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        await asyncio.sleep(0.5)
        assert len(b.up.all(BotStartedSpeakingFrame)) == len(b.up.all(BotStoppedSpeakingFrame)) == 1
        assert 1.05 < b.out.seconds() < 1.4
        assert box.rate == 24000


async def test_interruption():
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 5.0)
        await until(lambda: b.out.seconds() > 0.8)
        cut = time.monotonic()
        await b.worker.queue_frames([InterruptionFrame()])
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        await asyncio.sleep(0.6)
        assert b.out.heard[-1][0] - cut < 0.4
        assert len(box.said("agent.interrupt")) == 1
        before = b.out.seconds()
        await b.worker.queue_frames([InterruptionFrame()])  # nothing to interrupt
        await say(b, 0.6, context="d")
        await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
        assert 0.5 < b.out.seconds() - before < 0.75
        assert len(box.said("agent.interrupt")) == 1
        assert [f.context_id for f in b.down.all(TTSStoppedFrame)] == ["d"]


async def test_two_in_a_row_and_a_goodbye_that_is_said_to_the_end():
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 0.7, context="a")
        await say(b, 1.5, context="b")
        await b.worker.stop_when_done()
        await asyncio.wait_for(asyncio.shield(b.run), 10)
        assert 2.0 < b.out.seconds() < 2.4
        assert [f.context_id for f in b.down.all(TTSStoppedFrame)] == ["a", "b"]
        assert not box.live


async def test_no_end_from_the_voice():
    """A model that never says it is done: the utterance ends by itself."""
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 0.5, end=False)
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        assert len(box.said("agent.speak_end")) == 1


@pytest.mark.parametrize(
    ("status", "detail"),
    [(402, {"code": "insufficient_balance", "message": "no money"}), (401, "Invalid key")],
)
async def test_cannot_start(status, detail):
    async with Box() as box:
        box.answers = [(status, {"detail": detail})]
        async with bot(box) as b:
            await say(b, 0.6)  # comes before the answer and is not lost
            await until(lambda: b.up.all(BotStoppedSpeakingFrame))
            assert 0.5 < b.out.seconds() < 0.7
            error = b.up.all(ErrorFrame)[0]
            assert "goes on without it" in error.error and not b.avatar.is_usable
        assert [c[0] for c in box.calls] == ["start"]


async def test_no_picture(monkeypatch):
    monkeypatch.setattr(stream, "_CONNECT_TIMEOUT", 1.0)
    async with Box() as box:
        box.media = False
        async with bot(box) as b:
            await until(lambda: b.up.all(ErrorFrame))
            assert "picture did not come" in b.up.all(ErrorFrame)[0].error
            assert not box.live
            await say(b, 0.5)
            await until(lambda: b.up.all(BotStoppedSpeakingFrame))


async def test_avatar_that_has_to_be_started_first():
    """The bot speaks by itself meanwhile, and the two never talk at once."""
    async with Box() as box:
        box.answers = [(202, {"status": "starting", "retry_after": 1})]
        async with bot(box) as b:
            await say(b, 3.0, context="own")
            await asyncio.wait_for(b.ready.wait(), 10)
            await say(b, 0.5, context="own2")  # the first is still to be heard
            assert not box.said("agent.speak")
            await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
            await asyncio.sleep(0.2)
            await say(b, 0.5, context="hers")
            await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 3)
            assert len(box.said("agent.speak")) == 1
            assert 3.8 < b.out.seconds() < 4.2


async def test_slow_avatar(monkeypatch):
    """The greeting doesn't wait for long; the avatar takes over once it is there."""
    monkeypatch.setattr(video, "_PATIENCE", 0.5)
    async with Box() as box:
        box.slow = 2.0
        async with bot(box) as b:
            began = time.monotonic()
            await say(b, 0.5, context="own")
            await until(lambda: b.up.all(BotStoppedSpeakingFrame))
            assert time.monotonic() - began < 1.5
            await asyncio.wait_for(b.ready.wait(), 10)
            await say(b, 0.5, context="hers")
            await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
            assert len(box.said("agent.speak")) == 1


async def test_visitor_speaks_while_starting():
    async with Box() as box:
        box.slow = 0.5
        async with bot(box) as b:
            await b.worker.queue_frames([UserStartedSpeakingFrame()])
            await until(lambda: box.calls)
            assert not b.ready.is_set()
            await until(lambda: box.said("agent.start_listening"))
            await b.worker.queue_frames([UserStoppedSpeakingFrame()])
            await until(lambda: box.said("agent.stop_listening"))


async def test_visitor_gone_while_starting():
    async with Box() as box:
        box.slow = 0.5
        async with bot(box) as b:
            await until(lambda: box.calls)
        assert not box.live and [c[0] for c in box.calls] == ["start", "stop"]
        box.answers, box.slow, box.calls = [(202, {"retry_after": 30})], 0.0, []
        began = time.monotonic()
        async with bot(box) as b:
            await until(lambda: box.calls)
            await asyncio.sleep(0.1)
            assert not b.ready.is_set()
        assert time.monotonic() - began < 5 and [c[0] for c in box.calls] == ["start"]


async def test_avatar_leaves():
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 3.0)
        await until(lambda: b.out.seconds() > 0.5)
        await box.ws.close(4001, "ended")
        await until(lambda: b.left)
        assert b.left == ["session_limit"]
        await until(lambda: not any(b.out.last))  # no frozen face
        await until(lambda: b.up.all(ErrorFrame) and not box.live)
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        before = b.out.seconds()
        await say(b, 0.6, context="own")
        await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
        assert 0.5 < b.out.seconds() - before < 0.7


async def test_connections_break():
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 3.0)
        await until(lambda: b.out.seconds() > 0.5)
        box.speech.clear()
        await box.ws.close(1011)
        await box.signal.close(1011)
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        pictures = b.out.pictures
        await until(lambda: b.out.pictures > pictures + 20)
        before = b.out.seconds()
        await say(b, 0.6, context="d")
        await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
        assert 0.45 < b.out.seconds() - before < 0.75
        assert not b.up.all(ErrorFrame) and box.live


@pytest.mark.parametrize("which", ["speech", "picture"])
async def test_own_voice_while_a_connection_is_down(which):
    """What is said in the gap is heard, and the avatar speaks again afterwards."""
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 3.0)
        await until(lambda: b.out.seconds() > 0.5)
        box.away.add(which)
        await (box.ws if which == "speech" else box.signal).close(1011)
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        spoken, before = len(box.said("agent.speak")), b.out.seconds()
        await say(b, 0.8, context="gap")
        await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
        assert 0.7 < b.out.seconds() - before < 0.9
        assert len(box.said("agent.speak")) == spoken  # the bot said it itself
        assert b.down.all(TTSStoppedFrame)[-1].context_id == "gap"

        box.away.clear()
        await until(lambda: b.avatar._link.up)
        await asyncio.sleep(0.4)  # what she was saying fades
        before = b.out.seconds()
        await say(b, 0.6, context="d")
        await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 3)
        assert 0.45 < b.out.seconds() - before < 0.75
        assert len(box.said("agent.speak")) == spoken + 1  # the avatar said it
        assert not b.up.all(ErrorFrame) and box.live


async def test_rest_of_a_reply_after_the_connection_broke():
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        await say(b, 0.8, end=False)
        await until(lambda: b.out.seconds() > 0.4)
        box.away.add("speech")
        await box.ws.close(1011)
        await until(lambda: not b.avatar._link.up and not b.avatar._saying)
        before = b.out.seconds()
        await say(b, 1.0)
        await until(lambda: b.out.seconds() - before > 0.85)

        box.away.clear()
        await until(lambda: b.avatar._link.up)
        await asyncio.sleep(0.4)
        before = b.out.seconds()
        await say(b, 0.6, context="d")
        await until(lambda: b.out.seconds() - before > 0.45)
        assert len(box.said("agent.speak")) == 2


@pytest.mark.parametrize("which", ["speech", "picture"])
async def test_connection_that_does_not_come_back(monkeypatch, which):
    """The bot goes on alone, says so, and the session is not billed any longer."""
    monkeypatch.setattr(stream, "_GIVE_UP_SECS", 1.0)
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        box.away.add(which)
        await (box.ws if which == "speech" else box.signal).close(1011)
        await until(lambda: b.left and not box.live)
        await until(lambda: b.up.all(ErrorFrame))
        await say(b, 0.6, context="own")
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        assert 0.5 < b.out.seconds() < 0.7


async def test_picture_stops():
    """The signalling stays, but nothing arrives any more: connect again."""
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        first = b.out.pictures
        await until(lambda: b.out.pictures > first + 5)
        await box.pcs[0].close()
        await until(lambda: len(box.pcs) == 2 and b.avatar._link.up)
        await say(b, 0.6)
        await until(lambda: b.up.all(BotStoppedSpeakingFrame))
        assert 0.45 < b.out.seconds() < 0.75 and not b.up.all(ErrorFrame)


async def test_avatar_does_not_say_it(monkeypatch):
    """What is never begun must not hold up what comes after it."""
    monkeypatch.setattr(video, "_NOT_SAID", 0.8)
    async with Box() as box, bot(box) as b:
        await asyncio.wait_for(b.ready.wait(), 10)
        box.deaf = True
        await say(b, 0.6, context="lost")
        await until(lambda: box.said("agent.speak_end"))
        box.deaf = False
        await until(lambda: b.up.all(BotStoppedSpeakingFrame) and not b.avatar._saying)
        await say(b, 0.6, context="d")
        await until(lambda: len(b.up.all(BotStoppedSpeakingFrame)) == 2)
        assert 0.45 < b.out.seconds() < 0.75


async def test_room_reports_after_an_interruption():
    """The avatar's reports have no names: a late one must not end the next utterance."""
    news = []

    def note(kind):
        async def add(name=""):
            news.append((kind, name))

        return add

    class Bot:
        identity, rpcs = "bot", []

        async def stream_bytes(self, **options):
            async def nothing(*_):
                pass

            info = SimpleNamespace(stream_id=options["name"])
            return SimpleNamespace(info=info, write=nothing, aclose=nothing)

        async def perform_rpc(self, **options):
            self.rpcs.append(options["method"])

    where = SimpleNamespace(participant_identity="her", transport=None)
    calls = SimpleNamespace(
        on_started=note("started"), on_finished=note("finished"), on_dropped=None, on_lost=None
    )
    link = RoomLink(where, calls, rate=24000)
    link._room = SimpleNamespace(local_participant=Bot())

    def report(who="her", **payload):
        return SimpleNamespace(caller_identity=who, payload=json.dumps(payload))

    for name in ("a", "b"):
        await link.speak(name, b"00")
        await link.end(name)
    await link._on_started(report())
    await link.interrupt()
    await link.speak("c", b"00")
    await link.end("c")
    await link._on_finished(report(playback_position=1, interrupted=True))
    await link._on_finished(report(playback_position=0, interrupted=True))
    assert await link._on_finished(report("visitor", interrupted=False)) == "reject"
    await link._on_started(report())
    await link._on_finished(report(playback_position=1, interrupted=False))
    await asyncio.sleep(0)
    assert news == [("started", "a"), ("started", "c"), ("finished", "c")]
    assert Bot.rpcs == ["lk.clear_buffer"]


async def test_listens_in_a_room():
    """The avatar doesn't hear the visitor in a room: the bot tells it when to look like it listens."""
    sent = []

    async def publish_data(payload, **options):
        sent.append((json.loads(payload), options["topic"], options["destination_identities"]))

    link = RoomLink(SimpleNamespace(participant_identity="her", transport=None), None, rate=24000)
    link._room = SimpleNamespace(local_participant=SimpleNamespace(publish_data=publish_data))
    await link.listen(True)
    await link.listen(False)
    assert sent == [({"listening": on}, "selvia.speech", ["her"]) for on in (True, False)]
