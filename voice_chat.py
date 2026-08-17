"""
voice_chat.py
Voice version of the chatbot:
  - You speak your question (recorded from your microphone)
  - It's transcribed locally using Whisper (faster-whisper)
  - The question is answered using your documents (same retrieval as chat.py)
  - The answer is spoken back to you out loud (pyttsx3, fully offline)

Extra setup needed (see README.md "Voice mode setup" section):
    pip install faster-whisper sounddevice soundfile pyttsx3

Run:
    python voice_chat.py

Usage:
    - Press Enter to start recording your question
    - Speak
    - Press Enter again to stop recording
    - Wait for the transcription, answer, and spoken reply
    - Say "quit" or "exit" (or type it if voice fails) to stop
"""

import queue
import threading
import platform
import subprocess

import numpy as np
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel

from rag_utils import ask, BOT_NAME

SAMPLE_RATE = 16000
RECORDING_FILE = "_voice_input.wav"
WHISPER_MODEL_SIZE = "base"  # options: tiny, base, small, medium (bigger = more accurate, slower)
IS_MAC = platform.system() == "Darwin"

# On macOS we use the built-in `say` command — it's more reliable than pyttsx3,
# which has known compatibility issues with newer pyobjc versions.
if not IS_MAC:
    import pyttsx3


def record_audio(filename=RECORDING_FILE, samplerate=SAMPLE_RATE):
    """Records from the microphone from one Enter press to the next."""
    print("\nPress Enter to start recording your question...")
    input()
    print("Recording... press Enter again to stop.")

    audio_queue = queue.Queue()
    stop_flag = threading.Event()

    def callback(indata, frames, time_info, status):
        audio_queue.put(indata.copy())

    def wait_for_enter():
        input()
        stop_flag.set()

    listener = threading.Thread(target=wait_for_enter, daemon=True)
    listener.start()

    with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32", callback=callback):
        while not stop_flag.is_set():
            sd.sleep(100)

    frames = []
    while not audio_queue.empty():
        frames.append(audio_queue.get())

    if not frames:
        return None

    audio = np.concatenate(frames, axis=0)
    sf.write(filename, audio, samplerate)
    return filename


def transcribe(filename, model):
    segments, _ = model.transcribe(filename)
    text = " ".join(segment.text.strip() for segment in segments)
    return text.strip()


import re

# Devanagari unicode block — if a reply contains these characters, we know it's Hindi
# and should switch to a Hindi voice instead of the default English one.
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def speak(text, tts_engine=None):
    if IS_MAC:
        if _DEVANAGARI_RE.search(text):
            # "Lekha" is macOS's built-in Hindi voice. Falls back to default
            # voice automatically if Lekha isn't installed on this Mac.
            result = subprocess.run(["say", "-v", "Lekha", text], capture_output=True)
            if result.returncode != 0:
                subprocess.run(["say", text])
        else:
            subprocess.run(["say", text])
    else:
        tts_engine.say(text)
        tts_engine.runAndWait()


def main():
    print("Loading speech-to-text model (first run downloads it)...")
    whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    print("Loading text-to-speech engine...")
    tts_engine = None if IS_MAC else pyttsx3.init()

    print(f"{BOT_NAME} is ready. Say 'quit' or 'exit' to stop.\n")

    history = []  # list of {"user": ..., "bot": ...} dicts, most recent last

    while True:
        audio_file = record_audio()
        if not audio_file:
            print("No audio captured, try again.")
            continue

        print("Transcribing...")
        question = transcribe(audio_file, whisper_model)
        if not question:
            print("Didn't catch that clearly, try again.")
            continue

        print(f"You said: {question}")

        if question.lower().strip(".!? ") in ("quit", "exit"):
            break

        try:
            answer, sources = ask(question, history=history)
        except Exception as e:
            print(f"Error: {e}\nMake sure you've run ingest.py and that Ollama is running.")
            continue

        print(f"\nBot: {answer}")
        print(f"(sources: {', '.join(set(sources))})\n")

        history.append({"user": question, "bot": answer})

        speak(answer, tts_engine)


if __name__ == "__main__":
    main()
