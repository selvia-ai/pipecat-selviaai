"""Stands in for Selvia AI: the API, the signalling server and the speech socket.

It says what it is told to say: the sound that comes in goes out by WebRTC, a little later than the
news about it, as with the real avatar.
"""

import asyncio
import base64
import contextlib
import fractions
import json
from collections import deque

import av
import numpy as np
import websockets
from aiohttp import web
from aiortc import (
    AudioStreamTrack,
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)

STEP = 960  # 20 ms at 48 kHz
LAG_STEPS = 13


class Picture(VideoStreamTrack):
    def __init__(self, box):
        super().__init__()
        self.box = box

    async def recv(self):
        pts, base = await self.next_timestamp()
        frame = av.VideoFrame.from_ndarray(
            np.full((180, 320, 3), 220 if self.box.sounding else 30, np.uint8), format="rgb24"
        )
        frame.pts, frame.time_base = pts, base
        return frame


class Voice(AudioStreamTrack):
    def __init__(self, box):
        super().__init__()
        self.box, self.n, self.late = box, 0, deque([None] * LAG_STEPS)
        self.begin = asyncio.get_running_loop().time()

    async def recv(self):
        self.n += 1
        wait = self.begin + self.n * 0.02 - asyncio.get_running_loop().time()
        await asyncio.sleep(max(0, wait))
        self.late.append(await self.box.next_step())
        step = self.late.popleft()
        step = np.zeros(STEP, "<i2") if step is None else step
        self.box.sounding = np.abs(step).max() > 500
        frame = av.AudioFrame.from_ndarray(np.repeat(step, 2).reshape(1, -1), layout="stereo")
        frame.sample_rate, frame.pts = 48000, self.n * STEP
        frame.time_base = fractions.Fraction(1, 48000)
        return frame


class Box:
    """Everything the package talks to.

    ``got`` has every message of the bot, ``calls`` every API request.
    """

    def __init__(self):
        self.got, self.calls, self.answers = [], [], []
        self.speech = deque()  # [name, samples left, no more comes, has begun]
        self.ws = self.signal = None
        self.sounding, self.relays = False, []
        self.media, self.slow, self.live = True, 0.0, set()
        self.away, self.deaf = (
            set(),
            False,
        )  # sockets that can't be opened; takes speech, says nothing
        self.pcs, self.servers, self.end_reason = [], [], "session_limit"

    async def __aenter__(self):
        app = web.Application()
        app.router.add_post("/v1/sessions", self.start)
        app.router.add_post("/v1/sessions/{id}/stop", self.stop)
        app.router.add_get("/v1/sessions/{id}", self.show)
        self.web = web.AppRunner(app)
        await self.web.setup()
        site = web.TCPSite(self.web, "127.0.0.1", 0)
        await site.start()
        self.api_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.servers = [
            await websockets.serve(h, "127.0.0.1", 0) for h in (self.signalling, self.render)
        ]
        self.ports = [s.sockets[0].getsockname()[1] for s in self.servers]
        return self

    async def __aexit__(self, *_):
        for pc in self.pcs:
            await pc.close()
        for server in self.servers:
            server.close()
        await self.web.cleanup()

    # -- the API --

    async def start(self, request):
        self.calls.append(("start", await request.json()))
        await asyncio.sleep(self.slow)
        if self.answers:
            status, body = self.answers.pop(0)
            return web.json_response(body, status=status)
        self.live.add("s1")
        return web.json_response(
            {
                "session_id": "s1",
                "player_url": f"http://127.0.0.1:{self.ports[0]}/render.html?sid=s1",
                "ws_url": f"ws://127.0.0.1:{self.ports[1]}/ws/render/1?token=t",
                "ice_servers": self.relays,
            },
            status=201,
        )

    async def stop(self, request):
        self.calls.append(("stop", request.match_info["id"]))
        self.live.discard(request.match_info["id"])
        return web.json_response({"status": "ended"})

    async def show(self, request):
        return web.json_response({"status": "ended", "end_reason": self.end_reason})

    # -- picture and sound --

    async def signalling(self, ws):
        if "picture" in self.away:
            return await ws.close(1011)
        self.signal, pc = ws, None
        await ws.send('{"type": "config", "peerConnectionOptions": {}}')
        async for raw in ws:
            m = json.loads(raw)
            if m["type"] == "listStreamers":
                await ws.send(json.dumps({"type": "streamerList", "ids": ["a"] * self.media}))
            elif m["type"] == "subscribe":
                pc = RTCPeerConnection()
                self.pcs.append(pc)
                pc.addTrack(Picture(self))
                pc.addTrack(Voice(self))
                await pc.setLocalDescription(await pc.createOffer())
                await ws.send(json.dumps({"type": "offer", "sdp": pc.localDescription.sdp}))
            elif m["type"] == "answer":
                await pc.setRemoteDescription(RTCSessionDescription(m["sdp"], "answer"))

    async def tell(self, kind, name):
        if self.ws:
            with contextlib.suppress(websockets.ConnectionClosed):
                await self.ws.send(json.dumps({"type": f"agent.{kind}", "source_event_id": name}))

    async def next_step(self):
        if not self.speech:
            return None
        s = self.speech[0]
        if not s[3] and len(s[1]):
            s[3] = True
            await self.tell("speak_started", s[0])
        step, s[1] = s[1][:STEP], s[1][STEP:]
        if s[2] and not len(s[1]):
            self.speech.popleft()
            await self.tell("speak_ended", s[0])
        return np.pad(step, (0, STEP - len(step))).astype("<i2")

    # -- the speech --

    async def render(self, ws):
        if "speech" in self.away:
            return await ws.close(1011)
        self.ws, self.rate = ws, int(ws.request.path.split("sample_rate=")[1])
        self.speech.clear()  # every connection starts anew
        await ws.send('{"type": "session.state_updated", "state": "connected"}')
        async for raw in ws:
            m = json.loads(raw) if isinstance(raw, str) else {"type": "more"}
            self.got.append(m)
            if self.deaf:
                continue
            if m["type"] in ("agent.speak", "more"):
                pcm = raw if m["type"] == "more" else base64.b64decode(m["audio"])
                samples = np.repeat(np.frombuffer(pcm, "<i2"), 48000 // self.rate)
                if m["type"] == "agent.speak":
                    self.speech.append([m["event_id"], samples, False, False])
                else:
                    self.speech[-1][1] = np.concatenate([self.speech[-1][1], samples])
            elif m["type"] == "agent.speak_end":
                self.speech[-1][2] = True
            elif m["type"] == "agent.interrupt" and self.speech:
                name = self.speech[0][0]
                self.speech.clear()
                await self.tell("speak_interrupted", name)

    def said(self, kind):
        return [m for m in self.got if m["type"] == kind]
