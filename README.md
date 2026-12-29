# Selvia AI for Pipecat

Give your [Pipecat](https://github.com/pipecat-ai/pipecat) bot a face: a realistic 3D avatar from
[Selvia AI](https://selviaai.com) speaks your bot's voice, live, with matching lips, expressions and gestures, and
stops at once when it is interrupted.

Your bot stays yours: speech recognition, language model, voice and transport.

[![A visitor talks with a Pipecat bot that has a Selvia AI avatar](https://selviaai.com/integrations/pipecat-demo.webp)](https://media.selviaai.com/pipecat/demo.mp4)

[Watch it](https://media.selviaai.com/pipecat/demo.mp4): a live conversation in one take, with an interruption (46 seconds).

**No bot of your own?** The avatar can also be the whole conversation: it listens, thinks and speaks by itself, uses your
tools and knowledge, and goes on a website with one line of code. See
[The avatar without a bot](#the-avatar-without-a-bot).

This package is made and maintained by Selvia AI, the company behind the avatars.

## Install

```bash
pip install pipecat-selviaai
pip install "pipecat-selviaai[livekit]"   # to send the avatar straight into a LiveKit room
```

You need an API key with the permissions `read` and `sessions`, and the id of one of your avatars. Both are in the
[console](https://console.selviaai.com): the key under Developers, the id on the avatar's page.

## Use

Put the avatar between the voice and the transport's output (`create_transport` takes these settings since Pipecat 1.19;
before that they go into your transport's parameters):

```python
from pipecat_selviaai import SelviaAIVideoService

transport = await create_transport(
    runner_args,
    video_out_enabled=True,
    video_out_is_live=True,
    video_out_width=960,
    video_out_height=540,
)

avatar = SelviaAIVideoService(api_key=os.environ["SELVIAAI_API_KEY"], agent_id=7)

pipeline = Pipeline(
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
)
```

### Straight into a LiveKit room

If your bot talks in a LiveKit room, the avatar can join that room itself. The visitor gets the full 1280×720 picture
directly from the avatar, and your bot has no video to carry:

```python
from pipecat_selviaai import LiveKitRoom, SelviaAIVideoService

transport = LiveKitTransport(
    url, token, room_name, params=LiveKitParams(audio_in_enabled=True, audio_out_enabled=True)
)

avatar = SelviaAIVideoService(
    api_key=os.environ["SELVIAAI_API_KEY"],
    agent_id=7,
    livekit_room=LiveKitRoom(transport=transport, room_name=room_name),
)
```

`LiveKitRoom` reads `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`, or takes them as `url`, `api_key` and
`api_secret`. They sign the avatar's token on your side; the secret is not sent to us. In your app, show the video track of
the participant `selviaai-avatar`. The LiveKit server must be reachable from the internet (`wss://`).

The avatar is a participant like any other, so your bot's `on_client_connected`, `on_client_disconnected` and
`on_first_participant_joined` are called for it too. The [example](https://github.com/selvia-ai/pipecat-selviaai/blob/main/examples/bot.py) shows how to tell it from a
visitor.

## Example

[`examples/bot.py`](https://github.com/selvia-ai/pipecat-selviaai/blob/main/examples/bot.py) is a complete bot in one file:

```bash
pip install "pipecat-selviaai[livekit]" "pipecat-ai[webrtc,silero,runner]" python-dotenv
export SELVIAAI_API_KEY=sk_live_... SELVIAAI_AGENT_ID=7 GROQ_API_KEY=... CARTESIA_API_KEY=...

python bot.py               # talk with it at http://localhost:7860/client
python bot.py -t livekit    # in a LiveKit room, which the avatar joins
```

## Options

| `SelviaAIVideoService(...)` | |
| --- | --- |
| `api_key`, `agent_id` | Your key and your avatar. Required. |
| `avatar_id` | Another face for this conversation (`GET /v1/catalog/faces`). |
| `look` | Another studio look, e.g. `{"backdrop": "library", "cameras": ["mid"], "face_light": 1.1}`. |
| `width`, `height` | Size of the picture your bot sends, 960×540 unless you say otherwise. Use the same numbers for `video_out_width` and `video_out_height`. The avatar is filmed in 1280×720. |
| `livekit_room` | Send the avatar straight into this LiveKit room. |
| `external_user_id`, `external_session_id` | Your own ids, kept with the session. |

During the conversation:

```python
await avatar.set_expression("enthusiasm", intensity=0.8)  # it also chooses fitting ones by itself
await avatar.set_stage(camera="close")  # far, mid, close, or auto
await avatar.set_stage(backdrop="library")


@avatar.event_handler("on_avatar_ready")
async def on_avatar_ready(service): ...


@avatar.event_handler("on_avatar_left")
async def on_avatar_left(service, reason): ...
```

## Good to know

- **The avatar's session, and its billing, ends with your pipeline**, however that ends. A goodbye before an `EndFrame` is
  said to the end first.
- **Your bot is never left without a voice.** While a broken connection to the avatar is being restored, the bot speaks with
  its own voice. If the avatar can't start, leaves, or is not back after 20 seconds, the bot goes on without it and reports
  a permanent error, so Pipecat's `ProcessorUnusablePolicy` lets you choose to end the call instead. When no avatar
  is free, one is started for you: that takes a minute or two, your bot talks by itself meanwhile, and the avatar takes over
  from there. On a free account a session lasts up to 5 minutes.
- **Voices with word times** (such as Cartesia or ElevenLabs) make expressions and gestures more exact. With Pipecat's
  expressive conversation (`PipelineParams(enable_expressive_conversation=True)`) the avatar's face follows the delivery the
  language model chose.
- **`BotStartedSpeakingFrame`, `BotStoppedSpeakingFrame` and the context follow the avatar**, not the voice service: after an
  interruption the context has what the visitor really heard.
- **Your visitors' audio stays with your bot.** We get the bot's speech and its words, and through the bot also
  when a visitor starts and stops speaking. In a LiveKit room the avatar's token does not let it hear or see anybody.
- **Computing power:** through the bot the picture is received, scaled and sent again, about one processor core at 960×540.
  Straight into a LiveKit room the bot carries no picture at all.
- **Network:** the bot's machine opens outgoing connections only: `wss://` and WebRTC over UDP.
  Behind a shared cloud address (a NAT gateway) the picture comes through our relay by itself; there is
  nothing to set up.

## The avatar without a bot

Set the avatar up at Selvia AI: its instructions, knowledge, voice and tools. Then put it on your website with one line of
code, open it from your app with one API call, or let it join a LiveKit room as the whole agent.
[selviaai.com/docs](https://selviaai.com/docs) shows all three.

## Prices

[selviaai.com/pricing](https://selviaai.com/pricing). With your own bot, a session is billed at the render price; the avatar
without a bot at the conversation price.

## Compatibility

Tested with Pipecat 1.19.0 on Python 3.12, over Pipecat's own WebRTC transport (`SmallWebRTCTransport`) and in LiveKit
rooms. Works with Pipecat 1.13 or newer (the package's tests pass with 1.13.0 too); the example needs 1.19.

## License

BSD 2-Clause
