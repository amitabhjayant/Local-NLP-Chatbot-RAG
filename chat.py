"""
chat.py
Interactive TEXT chat loop: type your question, it retrieves relevant chunks
from your documents and answers using a local Ollama model. Remembers the
recent conversation so follow-up questions and references like "it" or
"that" make sense.

Prerequisites:
    1. Install Ollama: https://ollama.com
    2. Pull a model:   ollama pull llama3.1:8b
    3. Run ingest.py first so chroma_db/ has your documents in it.

Run:
    python chat.py
"""

from rag_utils import ask, BOT_NAME


def main():
    print(f"{BOT_NAME} is ready. Type 'quit' to exit.\n")

    history = []  # list of {"user": ..., "bot": ...} dicts, most recent last

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        try:
            answer, sources = ask(question, history=history)
        except Exception as e:
            print(f"Error: {e}\nMake sure you've run ingest.py and that Ollama is running.")
            continue

        print(f"\nBot: {answer}")
        print(f"(sources: {', '.join(set(sources))})\n")

        history.append({"user": question, "bot": answer})


if __name__ == "__main__":
    main()
