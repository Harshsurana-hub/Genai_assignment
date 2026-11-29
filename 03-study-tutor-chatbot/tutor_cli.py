"""Interactive CLI for StudySpark Quick Tutor."""

import argparse
from pathlib import Path

from tutor.engine import QuickTutorEngine
from tutor.knowledge import StudyKnowledgeBase
from tutor.memory import SessionMemoryStore


def main() -> None:
    parser = argparse.ArgumentParser(description="StudySpark Quick Tutor CLI")
    parser.add_argument("question", nargs="?", help="Optional one-shot question")
    parser.add_argument("--session", default="cli_session", help="Conversation session ID")
    parser.add_argument("--pdf", type=Path, default=Path("./data/sample.pdf"), help="Study PDF path")
    args = parser.parse_args()

    kb = StudyKnowledgeBase()
    if args.pdf.exists():
        kb.ingest_pdf(args.pdf)
    memory = SessionMemoryStore(Path("./storage/tutor_sessions.db"))
    engine = QuickTutorEngine(kb=kb, memory=memory)

    if args.question:
        res = engine.ask(args.question, session_id=args.session)
        print(res.answer)
        if res.card:
            print(f"\n[{res.card.card_type.upper()}] {res.card.title}")
            for item in res.card.items:
                print(f"  • {item}")
        return

    while True:
        try:
            q = input("\nStudySpark > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = engine.ask(q, session_id=args.session)
        print(f"\n{res.answer}")
        if res.card:
            print(f"\n[{res.card.card_type.upper()}] {res.card.title}")
            for item in res.card.items:
                print(f"  • {item}")


if __name__ == "__main__":
    main()
