"""CLI entrypoint for building the handbook index and asking policy questions."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from policy_bot.chunker import split_into_clauses
from policy_bot.indexer import HandbookIndex
from policy_bot.loader import load_handbook
from policy_bot.responder import answer_policy_question

load_dotenv()

DEFAULT_PDF = Path(os.getenv("HANDBOOK_PDF", "./data/Employee Handbook and Workplace Policy Guide.pdf"))
DEFAULT_INDEX = Path(os.getenv("INDEX_PATH", "./index_cache/handbook_index.pkl"))


def build_or_load_index(pdf_path: Path = DEFAULT_PDF, index_path: Path = DEFAULT_INDEX, rebuild: bool = False) -> HandbookIndex:
    if index_path.exists() and not rebuild:
        return HandbookIndex.load(index_path)
    pages = load_handbook(pdf_path)
    clauses = split_into_clauses(pages)
    index = HandbookIndex(clauses)
    index.save(index_path)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description="Employee Handbook Policy Q&A CLI")
    parser.add_argument("question", nargs="?", help="Optional one-shot policy question")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the BM25 handbook index")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Path to handbook PDF")
    args = parser.parse_args()

    index = build_or_load_index(pdf_path=args.pdf, rebuild=args.rebuild)
    print(f"Handbook index ready ({len(index.clauses)} policy clauses).")

    if args.question:
        matches = index.search(args.question, top_k=3)
        reply = answer_policy_question(args.question, matches)
        print("\n" + reply.answer)
        return

    while True:
        try:
            q = input("\nAsk the handbook (or 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        matches = index.search(q, top_k=3)
        reply = answer_policy_question(q, matches)
        print("\n" + reply.answer)


if __name__ == "__main__":
    main()
