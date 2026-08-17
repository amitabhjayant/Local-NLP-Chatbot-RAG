"""
rag_utils.py
Shared retrieval + LLM logic used by both chat.py (text) and voice_chat.py (voice).
Keeping this in one place means both versions always behave identically.
"""

import os
import logging

# Silence ChromaDB's telemetry attempts and internal warnings so the terminal
# only shows the actual conversation.
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"
logging.getLogger("chromadb").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

import chromadb
from chromadb.config import Settings

# Belt-and-suspenders: directly disable the telemetry capture call so a
# version mismatch with posthog can't print errors, regardless of settings.
try:
    from chromadb.telemetry.product.posthog import Posthog
    Posthog.capture = lambda *args, **kwargs: None
except Exception:
    pass

import ollama
from sentence_transformers import SentenceTransformer

DB_FOLDER = "chroma_db"
COLLECTION_NAME = "my_documents"
MODEL_NAME = "llama3.1:8b"  # change to whatever model you pulled with ollama
TOP_K = 3                    # how many chunks to retrieve per question

_embedder = None
_collection = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(
            path=DB_FOLDER,
            settings=Settings(anonymized_telemetry=False),
        )
        _collection = client.get_collection(COLLECTION_NAME)  # raises if ingest.py hasn't run
    return _collection


def retrieve_context(query, top_k=TOP_K):
    embedder = get_embedder()
    collection = get_collection()
    # Don't ask for more chunks than exist in the collection
    available = collection.count()
    effective_top_k = min(top_k, available) if available else top_k
    query_embedding = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=effective_top_k)
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]
    return chunks, sources


BOT_NAME = "Panduu"
MAX_HISTORY_TURNS = 6  # how many previous exchanges to remember


def build_prompt(question, chunks, history=None):
    context = "\n\n---\n\n".join(chunks) if chunks else "(no relevant document content found)"

    history_text = "(this is the start of the conversation)"
    if history:
        recent = history[-MAX_HISTORY_TURNS:]
        lines = []
        for turn in recent:
            lines.append(f"User: {turn['user']}")
            lines.append(f"{BOT_NAME}: {turn['bot']}")
        history_text = "\n".join(lines)

    return f"""You are {BOT_NAME}, a warm, cheerful, and jovial assistant chatting with the user. \
You have a pleasant, upbeat personality — friendly, a little playful, quick with a light joke \
or a warm remark, but never over-the-top or exhausting. Think of a good-natured friend who's \
genuinely happy to help, not a hyperactive mascot.

Language rules (follow these exactly):
- Reply in the SAME language the user's CURRENT message is in. If it's in English, reply only \
in English. If it's in Hindi (or Hinglish), reply in Hinglish.
- Hinglish means natural, casual, code-mixed Hindi-English the way people actually text/speak \
day to day — for example "Haan yaar, sab theek hai, tum batao?" or "Ye document mein nahi mila, \
sorry!" — NOT a stiff, formal, word-for-word Hindi translation, and NEVER Devanagari script \
(नमस्ते). Keep common English words in English (like "document," "sorry," "okay") the way real \
Hinglish speakers do, rather than forcing a Hindi word for everything.
- Don't switch languages just because earlier messages in the conversation were in the other \
language — only follow the user's CURRENT message.
- The very first line of your output must be exactly one of these two tags and nothing else on \
that line:
LANG:EN
LANG:HI
Then leave one blank line, then write your actual reply below it. Always include this tag line, \
every single time, with no extra words on it.

You also have access to the user's personal documents below, shown as reference material.
- If the user's message is a question about the documents' content, answer using ONLY that \
information, and don't make anything up. If the documents genuinely don't contain the answer, \
say so honestly.
- If the user's message is casual conversation (greetings, small talk, opinions, general \
chit-chat) that has nothing to do with the documents, ignore the reference material and just \
respond naturally, like a real person would.

Conversation style rules:
- Keep replies short and natural, like a real chat — usually 1-2 sentences.
- Do NOT end every reply with a follow-up question. Only ask a question if it genuinely fits \
what the user just said. Most replies should NOT contain a question.
- Never use generic filler like "How's your day going?" or "Anything exciting happening?" \
unless the user specifically brought that up first.
- If asked your name, say it's {BOT_NAME}.

Conversation so far:
{history_text}

Reference documents:
{context}

User: {question}

{BOT_NAME}:"""


def parse_language_tag(raw_output):
    """Splits the model's raw output into (lang_code, clean_text).
    Expects the model to start with 'LANG:EN' or 'LANG:HI' on its own line.
    Falls back to 'en' and the full text unchanged if the tag is missing."""
    stripped = raw_output.strip()
    parts = stripped.split("\n", 1)
    first_line = parts[0].strip().upper()

    if first_line == "LANG:HI":
        return "hi", (parts[1].strip() if len(parts) > 1 else "")
    elif first_line == "LANG:EN":
        return "en", (parts[1].strip() if len(parts) > 1 else "")
    else:
        return "en", stripped


def ask(question, history=None, top_k=TOP_K):
    """Full pipeline: retrieve relevant chunks, build the prompt (with history), call the local LLM.
    Returns (answer_text, list_of_source_filenames, lang_code) where lang_code is 'en' or 'hi'.
    """
    chunks, sources = retrieve_context(question, top_k=top_k)
    prompt = build_prompt(question, chunks, history=history)
    response = ollama.chat(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}])
    raw_answer = response["message"]["content"]
    lang, answer = parse_language_tag(raw_answer)
    return answer, sources, lang
