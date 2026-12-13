from pathlib import Path

from docx import Document

from sourcebound.loaders import load_html, load_markdown, load_path

ROOT = Path(__file__).resolve().parents[1]


def test_markdown_heading_paths():
    loaded = load_markdown(
        "# Leave policy\n\n## Annual leave\n\nEighteen days.\n\n## Sick leave\n\nTwelve days.\n",
        "fallback",
    )
    assert loaded.title == "Leave policy"
    assert [section.heading for section in loaded.sections] == [
        "Leave policy / Annual leave",
        "Leave policy / Sick leave",
    ]
    assert "Eighteen days." in loaded.canonical_text()


def test_html_heading_paths_skip_scripts():
    loaded = load_html(
        "<html><body><script>secret</script><h1>API support</h1>"
        "<h2>Rate limits</h2><p>600 requests per minute.</p></body></html>",
        "fallback",
    )
    assert loaded.title == "API support"
    assert loaded.sections[0].heading == "API support / Rate limits"
    assert "600 requests per minute." in loaded.sections[0].body
    assert "secret" not in loaded.canonical_text()


def test_docx_heading_styles(tmp_path: Path):
    path = tmp_path / "notes.docx"
    document = Document()
    document.add_heading("Data retention", level=1)
    document.add_heading("Logs", level=2)
    document.add_paragraph("Application logs are kept for 90 days.")
    document.save(path)
    loaded = load_path(path)
    assert loaded.title == "Data retention"
    assert loaded.sections[0].heading == "Data retention / Logs"
    assert "90 days" in loaded.sections[0].body


def test_sample_pdf_sections():
    loaded = load_path(ROOT / "corpus" / "office-access.pdf")
    headings = [section.heading for section in loaded.sections]
    assert "Lost badge" in headings
    assert "Hours" in headings
    text = loaded.canonical_text()
    assert "issued within 24 hours" in text
    assert "08:00 to 20:00 IST" in text
