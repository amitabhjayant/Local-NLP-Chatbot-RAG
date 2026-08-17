# Local RAG Chatbot

A chatbot that answers questions using your own documents — fully offline,
no API keys, no cloud calls.

## How it works
1. `ingest.py` reads `.txt`, `.pdf`, and `.docx` files from `docs/`, splits
   them into chunks, embeds them, and stores them in a local vector database
   (ChromaDB).
2. `chat.py` takes your question, finds the most relevant chunks, and asks
   a local LLM (via Ollama) to answer using that context.

## Setup

```bash
# 1. Install Ollama (one-time): https://ollama.com/download
# 2. Pull a small model
ollama pull llama3.2:3b

# 3. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 4. Install Python dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Add your own .txt, .pdf, or .docx files to docs/ (a sample.txt is included to test with)

# Build/refresh the vector database
python ingest.py

# Start chatting (text mode, terminal)
python chat.py

# OR start chatting by voice (speak questions, hear answers, terminal)
python voice_chat.py

# OR use the desktop window (no extra installs — uses Tkinter, built into Python)
python gui.py
```

## New: Hindi support

Panduu now understands and replies in Hindi automatically:
- Type in Hindi (Devanagari or Hinglish) → it replies in Hindi
- Ask it to "speak in Hindi" → it switches and stays in Hindi until told otherwise
- In voice mode / the GUI, Hindi replies are automatically spoken using macOS's built-in "Lekha" Hindi voice (falls back to the default voice if Lekha isn't installed on your Mac)
- Speech recognition (Whisper) already understands Hindi out of the box — no extra setup needed. If Hindi transcription accuracy feels rough, you can bump `WHISPER_MODEL_SIZE` in `voice_chat.py` (and `gui.py`) from `"base"` to `"small"` for noticeably better multilingual accuracy — still lightweight (~500MB), just a bit slower to load.

## New: Personality

Panduu now has a cheerful, warm, jovial personality baked into its instructions (in `rag_utils.py`) — friendly and a little playful without being over-the-top. You can tweak this tone anytime by editing the persona description at the top of `build_prompt()` in `rag_utils.py`.

## New: Desktop window (gui.py)

A proper application window instead of the terminal — type or click the 🎤 to speak (records a fixed 5-second clip, transcribes it, and replies, speaking the answer aloud automatically).

**Why Tkinter instead of a web-based UI (Streamlit/Gradio):** Tkinter ships with Python itself — no extra packages, no local web server, no browser tab. For a single-user desktop app like this, it's the lightest option on system resources while still giving you a real application window.

Example (text mode):
```
You: What database does this project use?
Bot: The project uses ChromaDB, a local vector database...
(sources: sample.txt)
```

Example (voice mode):
```
Press Enter to start recording your question...
Recording... press Enter again to stop.
You said: What database does this project use?
Bot: The project uses ChromaDB, a local vector database...
(sources: sample.txt)
[spoken out loud]
```

## Voice mode setup

Voice mode uses two extra local components:
- **faster-whisper** — converts your speech to text (downloads a small model on first run, similar to how Ollama downloads models)
- **pyttsx3** — reads the answer out loud using your OS's built-in voices (no internet needed)

They're already listed in `requirements.txt`, so `pip install -r requirements.txt` covers them. Two OS-specific notes:

**Mac:**
```bash
# pyttsx3 needs pyobjc to access macOS's speech voices
pip install pyobjc

# If you get a "PortAudio" error when running voice_chat.py:
brew install portaudio
```

**Windows/Linux:** usually works out of the box. If `sounddevice` complains about no PortAudio, Linux users can run:
```bash
sudo apt-get install portaudio19-dev   # Debian/Ubuntu
```

**How to use voice mode:** run `python voice_chat.py`, press Enter, ask your question out loud, press Enter again to stop recording. It'll print what it heard, print the answer, and speak the answer aloud. Say "quit" or "exit" to stop.

If transcription seems inaccurate, upgrade the model in `voice_chat.py` — change `WHISPER_MODEL_SIZE = "base"` to `"small"` or `"medium"` (slower but more accurate).

## Notes / next steps
- Supported file types: `.txt`, `.pdf`, `.docx`. Scanned/image-only PDFs
  won't extract text (they'd need OCR first) — text-based PDFs work fine.
- If answers are slow, try a smaller model (`ollama pull phi3`) or reduce
  `TOP_K` in `chat.py`.
- If you have a GPU, Ollama will use it automatically — no config needed.
- Re-run `ingest.py` any time you add or change documents in `docs/`.
