import os
import sys
import time
import json
import asyncio
import threading

import numpy as np
import sounddevice as sd

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Configure Windows console to handle UTF-8 and ANSI escape sequences
if sys.platform == "win32":
    os.system("")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


# ============================================================
# 1. LOAD API KEY
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY was not found in your .env file."
    )


# ============================================================
# 2. GEMINI LIVE CONFIGURATION
# ============================================================

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.1-flash-live-preview"

CONFIG = types.LiveConnectConfig(
    response_modalities=["AUDIO"],

    # System instruction to ensure Gemini listens attentively and responds clearly
    system_instruction=types.Content(
        parts=[types.Part.from_text(
            text="You are a helpful, clear, and attentive AI voice assistant. Listen carefully to the user's speech, transcribe it accurately, and respond concisely and naturally in spoken conversation."
        )]
    ),

    # Transcribe both user speech input and AI speech output
    input_audio_transcription=types.AudioTranscriptionConfig(),
    output_audio_transcription=types.AudioTranscriptionConfig(),

    speech_config=types.SpeechConfig(
        voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                voice_name="Zephyr"
            )
        )
    ),
)


# ============================================================
# 3. AUDIO SETTINGS
# ============================================================

# Speaker output settings (Gemini outputs 24kHz 16-bit PCM mono)
SAMPLE_RATE = 24000
CHANNELS = 1
SAMPLE_WIDTH = 2

# Microphone input settings (Capture at 16kHz 16-bit PCM mono)
INPUT_SAMPLE_RATE = 16000
INPUT_CHANNELS = 1

# Software Mic Gain Boost (Amplifies quiet microphone input)
MIC_GAIN = 1.8

# Buffer for outgoing audio to speakers
audio_buffer = bytearray()
buffer_lock = threading.Lock()

# Queue & Event Loop for incoming microphone audio frames
input_queue = None
main_loop = None
is_connected = False
mic_enabled = threading.Event()
mic_enabled.set()
last_audio_received = None

# #region agent log
_DEBUG_LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug-f2cbec.log")
_mic_skip_log_ts = 0.0


def _dbg(location, message, data=None, hypothesis_id=None, run_id="pre-fix"):
    payload = json.dumps({
        "sessionId": "f2cbec",
        "location": location,
        "message": message,
        "data": data or {},
        "timestamp": int(time.time() * 1000),
        "hypothesisId": hypothesis_id,
        "runId": run_id,
    }) + "\n"
    for path in (_DEBUG_LOG_PATH, os.path.join(os.getcwd(), "debug-f2cbec.log")):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(payload)
            return
        except Exception:
            continue
# #endregion


# ============================================================
# 4. SPEAKER AUDIO CALLBACK & HELPERS
# ============================================================

def audio_callback(outdata, frames, time_info, status):
    if status:
        print(f"\n[Speaker Notice: {status}]", flush=True)

    required_bytes = frames * CHANNELS * SAMPLE_WIDTH

    with buffer_lock:
        if len(audio_buffer) >= required_bytes:
            audio_bytes = bytes(audio_buffer[:required_bytes])
            del audio_buffer[:required_bytes]
        else:
            audio_bytes = bytes(audio_buffer)
            audio_buffer.clear()

    if audio_bytes:
        samples = np.frombuffer(audio_bytes, dtype=np.int16)
        samples_needed = frames * CHANNELS
        samples_to_copy = min(len(samples), samples_needed)
        outdata[:samples_to_copy, 0] = samples[:samples_to_copy]

        if samples_to_copy < samples_needed:
            outdata[samples_to_copy:, 0] = 0
    else:
        outdata.fill(0)


def add_audio(audio_data):
    with buffer_lock:
        audio_buffer.extend(audio_data)


def clear_audio_buffer():
    with buffer_lock:
        audio_buffer.clear()


# ============================================================
# 5. MICROPHONE AUDIO CALLBACK
# ============================================================

def mic_callback(indata, frames, time_info, status):
    global _mic_skip_log_ts
    if status:
        print(f"\n[Mic Notice: {status}]", flush=True)

    # Only queue audio when connected AND mic_enabled is explicitly set
    can_queue = (
        is_connected
        and mic_enabled.is_set()
        and input_queue is not None
        and main_loop is not None
        and main_loop.is_running()
    )
    # #region agent log
    now = time.monotonic()
    if not can_queue and (now - _mic_skip_log_ts) >= 2.0:
        _mic_skip_log_ts = now
        _dbg(
            "main.py:mic_callback",
            "mic frame skipped",
            {
                "is_connected": is_connected,
                "mic_enabled": mic_enabled.is_set(),
                "has_queue": input_queue is not None,
                "has_loop": main_loop is not None,
                "loop_running": main_loop.is_running() if main_loop else False,
            },
            hypothesis_id="B,E",
        )
    # #endregion
    if can_queue:
        # Apply software gain boost to amplify quiet mic signals
        if MIC_GAIN != 1.0:
            boosted = indata.astype(np.float32) * MIC_GAIN
            boosted = np.clip(boosted, -32768, 32767).astype(np.int16)
            pcm_bytes = boosted.tobytes()
        else:
            pcm_bytes = bytes(indata)

        main_loop.call_soon_threadsafe(input_queue.put_nowait, pcm_bytes)


# ============================================================
# 6. STREAM MICROPHONE AUDIO TO GEMINI
# ============================================================

async def send_mic_audio(session, queue):
    # Send audio in ~50ms chunks (1600 bytes at 16kHz 16-bit mono)
    CHUNK_SIZE = 1600
    SILENCE_CHUNK = b"\x00" * CHUNK_SIZE
    chunk_buffer = bytearray()

    try:
        while True:
            try:
                # Wait up to 1.0s for next mic frame without interleaving silence into live speech
                pcm_bytes = await asyncio.wait_for(queue.get(), timeout=1.0)
                chunk_buffer.extend(pcm_bytes)
                queue.task_done()

                # Drain any additional queued items
                while not queue.empty():
                    try:
                        pcm_bytes = queue.get_nowait()
                        chunk_buffer.extend(pcm_bytes)
                        queue.task_done()
                    except asyncio.QueueEmpty:
                        break

                # Send all available full speech chunks
                while len(chunk_buffer) >= CHUNK_SIZE:
                    send_data = bytes(chunk_buffer[:CHUNK_SIZE])
                    del chunk_buffer[:CHUNK_SIZE]

                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=send_data,
                            mime_type="audio/pcm;rate=16000"
                        )
                    )
                    await asyncio.sleep(0.001)

            except asyncio.TimeoutError:
                # #region agent log
                _dbg(
                    "main.py:send_mic_audio",
                    "idle timeout keepalive",
                    {
                        "is_connected": is_connected,
                        "mic_enabled": mic_enabled.is_set(),
                        "queue_size": queue.qsize(),
                        "chunk_buffer_len": len(chunk_buffer),
                    },
                    hypothesis_id="D",
                )
                # #endregion
                # Send 1 keepalive silence chunk if idle for 1.0s
                if is_connected:
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=SILENCE_CHUNK,
                            mime_type="audio/pcm;rate=16000"
                        )
                    )

    except asyncio.CancelledError:
        pass
    except Exception as e:
        # #region agent log
        _dbg("main.py:send_mic_audio", "sender task exited", {"error": str(e)}, hypothesis_id="D")
        # #endregion
        print(f"\n[Mic streaming notice: {e}]", flush=True)
    # #region agent log
    _dbg("main.py:send_mic_audio", "sender task loop ended", {"is_connected": is_connected}, hypothesis_id="D")
    # #endregion


# ============================================================
# 7. RECEIVE GEMINI RESPONSES, WATCHDOG & TURN FINALIZATION
# ============================================================

async def mic_watchdog():
    """Safety net watchdog: force re-enables mic if AI audio stops and
    speaker buffer drains, in case turn_complete is delayed or dropped."""
    global last_audio_received
    while True:
        await asyncio.sleep(0.2)
        if not mic_enabled.is_set() and last_audio_received is not None:
            idle_time = time.monotonic() - last_audio_received
            with buffer_lock:
                buffer_empty = (len(audio_buffer) == 0)

            # Safety net: if no AI audio for 1.8s AND speakers finished playing, re-enable mic
            if idle_time > 1.8 and buffer_empty:
                # #region agent log
                _dbg(
                    "main.py:mic_watchdog",
                    "watchdog re-enabled mic",
                    {"idle_time": round(idle_time, 2), "buffer_empty": buffer_empty},
                    hypothesis_id="B",
                )
                # #endregion
                print(f"\n[DEBUG] WATCHDOG fired after idle={idle_time:.2f}s", flush=True)
                last_audio_received = None
                while not input_queue.empty():
                    try:
                        input_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                mic_enabled.set()
                sys.stdout.write("\n\n🎧 Listening...")
                sys.stdout.flush()


async def finalize_turn():
    """Waits for the speaker buffer to fully drain, then re-enables the mic.
    Runs as an independent task so it NEVER blocks the receive_responses
    async-for loop (blocking it caused the 1011 keepalive ping timeout,
    since the loop stopped pulling messages off the websocket while
    waiting for local audio playback to finish)."""
    # #region agent log
    _dbg(
        "main.py:finalize_turn",
        "finalize_turn started",
        {"mic_enabled": mic_enabled.is_set(), "buffer_len": len(audio_buffer)},
        hypothesis_id="B,C",
    )
    # #endregion
    # Wait for speaker buffer to finish playing audio before re-enabling mic
    while True:
        with buffer_lock:
            if len(audio_buffer) == 0:
                break
        await asyncio.sleep(0.05)

    # Clear lingering items in mic queue collected during AI response
    while not input_queue.empty():
        try:
            input_queue.get_nowait()
        except asyncio.QueueEmpty:
            break

    if not mic_enabled.is_set():
        mic_enabled.set()
        sys.stdout.write("\n\n🎧 Listening...")
        sys.stdout.flush()
    # #region agent log
    _dbg(
        "main.py:finalize_turn",
        "finalize_turn finished",
        {"mic_enabled": mic_enabled.is_set(), "buffer_len": len(audio_buffer)},
        hypothesis_id="B,C",
    )
    # #endregion


async def receive_responses(session):
    global last_audio_received
    ai_label_printed = False
    user_label_printed = False
    interim_active = False

    receive_iteration = 0
    try:
        # #region agent log
        _dbg("main.py:receive_responses", "receiver task started", {}, hypothesis_id="A")
        # #endregion
        # SDK session.receive() yields one model turn then exits on turn_complete.
        # Re-enter the receive loop for every subsequent conversational turn.
        while is_connected:
            receive_iteration += 1
            # #region agent log
            _dbg(
                "main.py:receive_responses",
                "starting session.receive iteration",
                {"iteration": receive_iteration},
                hypothesis_id="A",
            )
            # #endregion
            async for response in session.receive():
                # -------------------------------------------------
                # 1. RECEIVE AUDIO DATA FROM AI
                # -------------------------------------------------
                if response.data:
                    # #region agent log
                    _dbg("main.py:receive_responses", "mic cleared for AI audio", {}, hypothesis_id="C")
                    # #endregion
                    mic_enabled.clear()
                    add_audio(response.data)
                    last_audio_received = time.monotonic()

                if response.server_content:
                    # ---------------------------------------------
                    # 2. INTERIM TRANSCRIPTION (REAL-TIME WHILE SPEAKING)
                    # ---------------------------------------------
                    if (
                        response.server_content.interim_input_transcription
                        and response.server_content.interim_input_transcription.text
                    ):
                        interim_text = response.server_content.interim_input_transcription.text.strip()
                        if interim_text:
                            sys.stdout.write(f"\r🎤 You (speaking...): {interim_text}\033[K")
                            sys.stdout.flush()
                            interim_active = True
                            user_label_printed = True
                            ai_label_printed = False

                    # ---------------------------------------------
                    # 3. FINAL TRANSCRIPTION OF USER'S SPEECH
                    # ---------------------------------------------
                    if (
                        response.server_content.input_transcription
                        and response.server_content.input_transcription.text
                    ):
                        user_text = response.server_content.input_transcription.text.strip()
                        if user_text:
                            sys.stdout.write(f"\r🎤 You: {user_text}\033[K\n")
                            sys.stdout.flush()
                            interim_active = False
                            user_label_printed = True
                            ai_label_printed = False

                    # ---------------------------------------------
                    # 4. TRANSCRIPTION OF AI'S SPEECH (TTS)
                    # ---------------------------------------------
                    if response.server_content.output_transcription:
                        text = response.server_content.output_transcription.text
                        if text:
                            mic_enabled.clear()
                            last_audio_received = time.monotonic()
                            if interim_active:
                                sys.stdout.write("\n")
                                interim_active = False
                            if not ai_label_printed:
                                sys.stdout.write("\n🤖 Gemini: ")
                                ai_label_printed = True
                                user_label_printed = False
                            sys.stdout.write(text)
                            sys.stdout.flush()

                    # ---------------------------------------------
                    # 5. RESPONSE TURN COMPLETE (FAST PATH)
                    # ---------------------------------------------
                    if response.server_content.turn_complete:
                        print("\n[DEBUG] turn_complete received!", flush=True)
                        # #region agent log
                        _dbg(
                            "main.py:receive_responses",
                            "turn_complete received",
                            {"mic_enabled": mic_enabled.is_set(), "iteration": receive_iteration},
                            hypothesis_id="A,B",
                        )
                        # #endregion

                        # IMPORTANT: do NOT await/block here. Schedule the drain-wait
                        # and mic re-enable as a separate task so this loop keeps
                        # consuming websocket messages (and stays responsive to
                        # keepalive pings) the whole time.
                        asyncio.create_task(finalize_turn())

                        if interim_active:
                            sys.stdout.write("\n")
                            interim_active = False

                        last_audio_received = None
                        ai_label_printed = False
                        user_label_printed = False

            # #region agent log
            _dbg(
                "main.py:receive_responses",
                "session.receive iteration ended, restarting",
                {
                    "iteration": receive_iteration,
                    "mic_enabled": mic_enabled.is_set(),
                    "is_connected": is_connected,
                },
                hypothesis_id="A",
            )
            # #endregion

    except asyncio.CancelledError:
        pass
    except Exception as e:
        # #region agent log
        _dbg("main.py:receive_responses", "receiver task error", {"error": str(e)}, hypothesis_id="A")
        # #endregion
        print(f"\n[Receiver notice: {e}]", flush=True)


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

async def main():
    global input_queue, main_loop, is_connected
    main_loop = asyncio.get_running_loop()
    input_queue = asyncio.Queue()

    print("=" * 60)
    print("      🚀 GEMINI LIVE VOICE AGENT (REAL-TIME VOICE & TEXT)")
    print("=" * 60)
    print("⏳ [1/3] Initializing audio devices (Mic & Speakers)...")

    # Open speaker stream (Output)
    try:
        speaker_stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            callback=audio_callback,
            blocksize=480,
            latency="low"
        )
        speaker_stream.start()
    except Exception as e:
        print(f"\n❌ Could not open speaker output device:\n{e}")
        return

    # Open microphone stream (Input)
    try:
        mic_stream = sd.InputStream(
            samplerate=INPUT_SAMPLE_RATE,
            channels=INPUT_CHANNELS,
            dtype="int16",
            callback=mic_callback,
            blocksize=512,
            latency="low"
        )
        mic_stream.start()
    except Exception as e:
        print(f"\n❌ Could not open microphone input device:\n{e}")
        speaker_stream.stop()
        speaker_stream.close()
        return

    print("🌐 [2/3] Connecting to Gemini Live API WebSocket...")

    # Connect to Gemini Live API
    try:
        async with client.aio.live.connect(
            model=MODEL,
            config=CONFIG
        ) as session:
            # Enable mic stream sending now that connection is active
            is_connected = True

            # Clear any initial buffer items collected during startup
            while not input_queue.empty():
                try:
                    input_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break

            print("✅ [3/3] Connected successfully!\n")
            print("=" * 60)
            print("🟢 READY! Gemini Live Voice Agent initialized.")
            print("⚡ Speak over the AI at any time to interrupt it.")
            print("❌ Press Ctrl+C to exit.")
            print("=" * 60)
            print("\n🎧 Listening...", end="", flush=True)

            receiver_task = asyncio.create_task(receive_responses(session))
            sender_task = asyncio.create_task(send_mic_audio(session, input_queue))
            watchdog_task = asyncio.create_task(mic_watchdog())

            try:
                await asyncio.gather(receiver_task, sender_task, watchdog_task)
            except (asyncio.CancelledError, KeyboardInterrupt):
                pass
            finally:
                receiver_task.cancel()
                sender_task.cancel()
                watchdog_task.cancel()
                await asyncio.gather(receiver_task, sender_task, watchdog_task, return_exceptions=True)

    except Exception as e:
        print(f"\n❌ Gemini connection error:\n{e}")
    finally:
        is_connected = False
        try:
            mic_stream.stop()
            mic_stream.close()
            speaker_stream.stop()
            speaker_stream.close()
        except Exception:
            pass
        print("\nSession ended. Goodbye!")


# ============================================================
# START
# ============================================================

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nProgram interrupted. Exiting...")