"""Terminal version.  Run:  python cli.py"""
import os

import bot


def main():
    faqs = bot.load_faqs()
    key = os.getenv("GEMINI_API_KEY", "")
    model = os.getenv("GEMINI_MODEL", bot.DEFAULT_MODEL)
    print(f"Customer Support FAQ Bot ({'AI' if key else 'offline'} mode). Type 'exit' to quit.")
    history = []
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        result = bot.get_response(question, faqs, key, model, history)
        if result["warning"]:
            print("Note:", result["warning"])
        print("Bot:", result["answer"])
        history.append({"question": question, "answer": result["answer"]})


if __name__ == "__main__":
    main()
