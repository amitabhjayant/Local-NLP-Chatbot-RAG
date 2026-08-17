"""
gui.py
A dedicated desktop window for Panduu — built with Tkinter, which ships with
Python itself, so this adds ZERO extra dependencies and near-zero extra
resource usage (unlike a web-based UI, which would run a local server plus a
full browser tab just to show one chat window).

Run:
    python gui.py

Voice input (the mic button) only appears if your voice_chat.py dependencies
are already installed — if not, the app still works fine in text-only mode.

Click the mic button once to start recording, click again to stop — no fixed
time limit, so you can speak for as long or as short as you like.
"""

import queue
import threading
import tkinter as tk
from tkinter import scrolledtext

from rag_utils import ask, BOT_NAME

# Voice is optional: if faster-whisper / sounddevice aren't installed, the
# GUI still works, it just skips the mic button instead of crashing.
try:
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
    from faster_whisper import WhisperModel
    from voice_chat import speak, WHISPER_MODEL_SIZE, SAMPLE_RATE
    VOICE_AVAILABLE = True
except Exception:
    VOICE_AVAILABLE = False

GUI_RECORDING_FILE = "_gui_voice_input.wav"

# Panda-inspired palette: black / white / soft bamboo green accent
BG_MAIN = "#f5f5f0"
BG_CHAT = "#ffffff"
FG_USER = "#2b2b2b"
FG_BOT = "#1a5c3a"
ACCENT = "#3fa66b"       # bamboo green
ACCENT_DARK = "#2f8253"
RECORD_RED = "#e05353"
RECORD_RED_DARK = "#c94343"


class PanduuApp:
    def __init__(self, root):
        self.root = root
        self.history = []
        self.whisper_model = None       # loaded lazily, only the first time voice is used
        self.is_recording = False
        self._audio_queue = None
        self._stream = None

        root.title(BOT_NAME)
        root.geometry("540x700")
        root.configure(bg=BG_MAIN)

        # --- Header: panda avatar + name + tagline ---
        header = tk.Frame(root, bg=BG_MAIN)
        header.pack(fill="x", padx=14, pady=(14, 6))

        avatar = tk.Label(header, text="🐼", font=("Helvetica", 34), bg=BG_MAIN)
        avatar.pack(side="left")

        title_box = tk.Frame(header, bg=BG_MAIN)
        title_box.pack(side="left", padx=(10, 0))
        tk.Label(title_box, text=BOT_NAME, font=("Helvetica", 20, "bold"),
                 bg=BG_MAIN, fg="#222").pack(anchor="w")
        tk.Label(title_box, text="your cheerful local AI buddy", font=("Helvetica", 10),
                 bg=BG_MAIN, fg="#777").pack(anchor="w")

        # --- Chat transcript area ---
        chat_frame = tk.Frame(root, bg=ACCENT, bd=0)
        chat_frame.pack(fill="both", expand=True, padx=14, pady=(4, 6))

        self.chat_display = scrolledtext.ScrolledText(
            chat_frame, wrap=tk.WORD, state="disabled", font=("Helvetica", 12),
            bg=BG_CHAT, relief="flat", padx=14, pady=14, borderwidth=0,
        )
        self.chat_display.pack(fill="both", expand=True, padx=2, pady=2)
        self.chat_display.tag_config("user", foreground=FG_USER, spacing3=12,
                                      font=("Helvetica", 12, "bold"))
        self.chat_display.tag_config("bot", foreground=FG_BOT, spacing3=12)

        # --- Status line (thinking / recording / transcribing) ---
        self.status_var = tk.StringVar(value="")
        status_label = tk.Label(root, textvariable=self.status_var, bg=BG_MAIN,
                                 fg="#8a6d3b", font=("Helvetica", 10, "italic"))
        status_label.pack(fill="x", padx=16)

        # --- Input row ---
        input_frame = tk.Frame(root, bg=BG_MAIN)
        input_frame.pack(fill="x", padx=14, pady=(4, 14))

        self.entry = tk.Entry(input_frame, font=("Helvetica", 12), relief="solid",
                               bd=1, highlightthickness=0)
        self.entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", lambda event: self.send_message())
        self.entry.focus()

        send_btn = tk.Button(input_frame, text="Send", command=self.send_message,
                              bg=ACCENT, fg="white", activebackground=ACCENT_DARK,
                              activeforeground="white", relief="flat", font=("Helvetica", 11, "bold"),
                              padx=14, pady=6, bd=0, cursor="hand2")
        send_btn.pack(side="left")

        if VOICE_AVAILABLE:
            self.mic_btn = tk.Button(input_frame, text="🎤", command=self.toggle_recording,
                                      bg=ACCENT, fg="white", activebackground=ACCENT_DARK,
                                      relief="flat", font=("Helvetica", 14), width=3,
                                      bd=0, cursor="hand2")
            self.mic_btn.pack(side="left", padx=(8, 0))

        self.append_message(BOT_NAME, "Namaste! Main Panduu hoon 🐼 Ask me anything — English ya Hindi, jaisa bhi aapko theek lage!", "bot")

    def append_message(self, sender, text, tag):
        self.chat_display.configure(state="normal")
        self.chat_display.insert(tk.END, f"{sender}\n", (tag,))
        self.chat_display.insert(tk.END, f"{text}\n\n", (tag,))
        self.chat_display.configure(state="disabled")
        self.chat_display.see(tk.END)

    # --- Text input flow ---
    def send_message(self):
        question = self.entry.get().strip()
        if not question:
            return
        self.entry.delete(0, tk.END)
        self.append_message("You", question, "user")
        self.status_var.set("Panduu is thinking...")
        threading.Thread(target=self._get_answer, args=(question, False), daemon=True).start()

    def _get_answer(self, question, speak_reply):
        try:
            answer, _sources, lang = ask(question, history=self.history)
        except Exception as e:
            answer, lang = f"Something went wrong: {e}", "en"
        self.history.append({"user": question, "bot": answer})

        def update_ui():
            self.status_var.set("")
            self.append_message(BOT_NAME, answer, "bot")

        self.root.after(0, update_ui)
        if speak_reply and VOICE_AVAILABLE:
            speak(answer, lang=lang)

    # --- Voice input flow: click to start, click again to stop (flexible length) ---
    def toggle_recording(self):
        if not self.is_recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        if self.whisper_model is None:
            self.status_var.set("Loading speech model (first time only)...")
            threading.Thread(target=self._load_model_then_record, daemon=True).start()
            return
        self._begin_stream()

    def _load_model_then_record(self):
        self.whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        self.root.after(0, self._begin_stream)

    def _begin_stream(self):
        self.is_recording = True
        self._audio_queue = queue.Queue()
        self.mic_btn.config(text="⏹", bg=RECORD_RED, activebackground=RECORD_RED_DARK)
        self.status_var.set("Listening... click the button again to stop")

        def callback(indata, frames, time_info, status):
            self._audio_queue.put(indata.copy())

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", callback=callback)
        self._stream.start()

    def _stop_recording(self):
        self.is_recording = False
        self.mic_btn.config(text="🎤", bg=ACCENT, activebackground=ACCENT_DARK)
        self.status_var.set("Transcribing...")

        self._stream.stop()
        self._stream.close()

        frames = []
        while not self._audio_queue.empty():
            frames.append(self._audio_queue.get())

        if not frames:
            self.status_var.set("Didn't catch any audio — try again.")
            return

        audio = np.concatenate(frames, axis=0)
        sf.write(GUI_RECORDING_FILE, audio, SAMPLE_RATE)

        threading.Thread(target=self._transcribe_and_answer, daemon=True).start()

    def _transcribe_and_answer(self):
        segments, _ = self.whisper_model.transcribe(GUI_RECORDING_FILE)
        question = " ".join(s.text.strip() for s in segments).strip()

        if not question:
            self.root.after(0, lambda: self.status_var.set("Didn't catch that clearly — try again."))
            return

        self.root.after(0, lambda: self.append_message("You (voice)", question, "user"))
        self.root.after(0, lambda: self.status_var.set("Panduu is thinking..."))
        self._get_answer(question, speak_reply=True)
        self.root.after(0, lambda: self.status_var.set(""))


def main():
    root = tk.Tk()
    PanduuApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
