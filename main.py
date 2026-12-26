"""Usage: python main.py ["question"] | --demo"""
import json
import sys
from datetime import datetime, timezone

from dotenv import load_dotenv

from llm_handler import answer
from vector_store import ROOT, build_store, retrieve


def ask(store, question: str) -> None:
    chunks = retrieve(store, question)
    try:
        reply = answer(question, chunks)
    except Exception as error:
        reply = f"LLM request failed: {error}"
    record = {"time": datetime.now(timezone.utc).isoformat(), "question": question,
              "retrieved_chunks": chunks, "answer": reply}
    print(json.dumps(record, indent=2))
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "retrieval_logs.jsonl", "a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")


def main() -> None:
    load_dotenv()
    store = build_store()
    args = sys.argv[1:]
    if args == ["--demo"]:
        for question in (ROOT / "sample_inputs" / "questions.txt").read_text().splitlines():
            ask(store, question)
    elif args:
        ask(store, " ".join(args))
    else:
        while question := input("Question (blank to quit): ").strip():
            ask(store, question)


if __name__ == "__main__":
    main()
