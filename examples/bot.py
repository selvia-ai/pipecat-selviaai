#
# Copyright (c) 2026, Selvia AI Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""A voice bot with a face.

    python bot.py               talk with it in your browser, http://localhost:7860/client
    python bot.py -t livekit    in a LiveKit room, which the avatar joins by itself

See the README for the keys it needs.
"""

import os

from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.runner.types import LiveKitRunnerArguments, RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.stt import CartesiaSTTService
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.workers.runner import WorkerRunner

from pipecat_selviaai import LiveKitRoom, SelviaAIVideoService

load_dotenv()

WIDTH, HEIGHT = 960, 540


async def bot(runner_args: RunnerArguments):
    """Run one conversation; the entry point of Pipecat's runner and of Pipecat Cloud."""
    if isinstance(runner_args, LiveKitRunnerArguments):
        # the avatar brings its own picture and sound into the room
        transport = await create_transport(runner_args)
        room = LiveKitRoom(transport=transport, room_name=runner_args.room_name)
    else:
        transport = await create_transport(
            runner_args,
            video_out_enabled=True,
            video_out_is_live=True,
            video_out_width=WIDTH,
            video_out_height=HEIGHT,
        )
        room = None

    stt = CartesiaSTTService(api_key=os.environ["CARTESIA_API_KEY"])
    llm = GroqLLMService(
        api_key=os.environ["GROQ_API_KEY"],
        settings=GroqLLMService.Settings(
            system_instruction="You are Clara, a friendly host. You talk with people by voice: "
            "answer in one to three spoken sentences, unless they ask for more, without lists "
            "or emojis.",
        ),
    )
    tts = CartesiaTTSService(
        api_key=os.environ["CARTESIA_API_KEY"],
        settings=CartesiaTTSService.Settings(voice="71a7ad14-091c-4e8e-a314-022ece01c121"),
    )
    avatar = SelviaAIVideoService(
        api_key=os.environ["SELVIAAI_API_KEY"],
        agent_id=int(os.environ["SELVIAAI_AGENT_ID"]),
        width=WIDTH,
        height=HEIGHT,
        livekit_room=room,
    )

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(LLMContext())
    worker = PipelineWorker(
        Pipeline(
            [
                transport.input(),
                stt,
                user_aggregator,
                llm,
                tts,
                avatar,
                transport.output(),
                assistant_aggregator,
            ]
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    greeted = False

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        nonlocal greeted
        if greeted or (room and client["id"] == room.participant_identity):
            return
        greeted = True
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        if room and client["id"] == room.participant_identity:
            return
        await runner.cancel()

    @avatar.event_handler("on_avatar_left")
    async def on_avatar_left(service, reason):
        logger.info(f"The avatar has left: {reason}")

    await runner.run()


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
