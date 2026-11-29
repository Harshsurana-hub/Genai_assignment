"""Tests for the Employee Handbook Policy Chatbot."""

from pathlib import Path

from policy_bot.chunker import split_into_clauses
from policy_bot.indexer import HandbookIndex
from policy_bot.loader import HandbookPage, clean_page_text, load_handbook
from policy_bot.responder import answer_policy_question


def test_clean_and_chunk():
    raw = "1. Attendance Policy\nEmployees must report ab-\nsences before 9 AM.\n\nPage 1 of 10"
    cleaned = clean_page_text(raw)
    assert "absences" in cleaned
    assert "Page 1 of 10" not in cleaned

    pages = [HandbookPage(page_number=1, raw_text=raw, cleaned_text=cleaned)]
    clauses = split_into_clauses(pages, target_words=50, overlap_words=10)
    assert len(clauses) >= 1
    assert clauses[0].section_title == "1. Attendance Policy"


def test_bm25_mmr_and_grounding():
    pages = [
        HandbookPage(
            1,
            "",
            "1. Attendance Policy\nEmployees must notify their manager at least 2 hours before a shift for unplanned absences.",
        ),
        HandbookPage(
            2,
            "",
            "2. Remote Work\nFull-time staff may work remotely up to two days per week with manager approval.",
        ),
    ]
    clauses = split_into_clauses(pages, target_words=40, overlap_words=5)
    index = HandbookIndex(clauses)

    hits = index.search("employee attendance absences notify manager", top_k=2)
    assert len(hits) >= 1
    assert "Attendance" in hits[0].clause.section_title

    reply = answer_policy_question("What is the attendance rule?", hits)
    assert reply.found_in_handbook is True

    empty_hits = index.search("quantum computing rocket fuel", top_k=2)
    missing_reply = answer_policy_question("What is the rocket fuel policy?", empty_hits)
    assert missing_reply.found_in_handbook is False


def test_sample_handbook_pdf():
    pdf = Path(__file__).resolve().parent.parent / "data" / "Employee Handbook and Workplace Policy Guide.pdf"
    if pdf.exists():
        pages = load_handbook(pdf)
        assert len(pages) > 0
        clauses = split_into_clauses(pages)
        assert len(clauses) > 5
