from sourcebound.chunking import chunk_document, split_text
from sourcebound.types import LoadedDocument, Section


def test_short_section_stays_one_chunk():
    document = LoadedDocument(
        "Leave policy",
        [
            Section(
                "Leave policy / Annual leave",
                "Employees accrue 18 working days of annual leave per year.",
            )
        ],
    )
    chunks = chunk_document(
        document,
        doc_id="leave-policy",
        source="leave-policy.md",
        doc_format="md",
        max_chars=800,
        overlap=120,
    )
    assert len(chunks) == 1
    assert chunks[0].section == "Leave policy / Annual leave"
    assert chunks[0].doc_id == "leave-policy"
    assert chunks[0].index == 0
    assert "18 working days" in chunks[0].text
    assert chunks[0].text.startswith("Leave policy / Annual leave.")


def test_sections_are_not_merged():
    document = LoadedDocument(
        "Leave policy",
        [
            Section(
                "Leave policy / Annual leave",
                "Annual leave is booked in the portal five days ahead.",
            ),
            Section(
                "Leave policy / Sick leave",
                "Sick leave needs a note after two consecutive days off.",
            ),
        ],
    )
    chunks = chunk_document(
        document,
        doc_id="leave-policy",
        source="leave-policy.md",
        doc_format="md",
        max_chars=800,
        overlap=120,
    )
    assert [chunk.section for chunk in chunks] == [
        "Leave policy / Annual leave",
        "Leave policy / Sick leave",
    ]
    assert [chunk.index for chunk in chunks] == [0, 1]
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_long_text_overlaps_on_a_word_boundary():
    paragraph = " ".join(f"word{i:03d}" for i in range(80))
    chunks = split_text(paragraph, max_chars=180, overlap=40)
    assert len(chunks) >= 3
    for left, right in zip(chunks, chunks[1:]):
        shared = [word for word in left.split()[-4:] if word in right.split()]
        assert shared, (left[-40:], right[:40])
    assert all(len(chunk) <= 180 for chunk in chunks)


def test_paragraphs_are_preferred_over_a_hard_cut():
    first = "A" * 100
    second = "B" * 100
    third = "C" * 100
    chunks = split_text(f"{first}\n\n{second}\n\n{third}", max_chars=220, overlap=20)
    assert len(chunks) == 2
    assert first in chunks[0] and second in chunks[0]
    assert third in chunks[1]
    assert first not in chunks[1]
