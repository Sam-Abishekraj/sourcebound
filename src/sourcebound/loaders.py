"""Read PDF, Markdown, HTML, and DOCX into heading sections.

Markdown, HTML, and DOCX have real headings. PDF does not, so a short title-case
line is treated as a heading. That heuristic is the weak loader; the sample
office-access PDF is written so its headings are short lines and its body
lines end with a period.
"""

from __future__ import annotations

import re
from pathlib import Path

from sourcebound.types import LoadedDocument, Section

SUPPORTED_SUFFIXES = {".md", ".markdown", ".html", ".htm", ".pdf", ".docx"}

_MD_HEADING = re.compile(r"^(#{1,3})[ \t]+(.+?)\s*$", re.MULTILINE)


def load_path(path: Path) -> LoadedDocument:
    suffix = path.suffix.lower()
    hint = path.stem.replace("-", " ")
    if suffix in {".md", ".markdown"}:
        return load_markdown(path.read_text(encoding="utf-8"), hint)
    if suffix in {".html", ".htm"}:
        return load_html(path.read_text(encoding="utf-8"), hint)
    if suffix == ".docx":
        return load_docx(path, hint)
    if suffix == ".pdf":
        return load_pdf(path, hint)
    raise ValueError(f"unsupported file type: {suffix or '(none)'}")


def load_markdown(raw: str, title_hint: str) -> LoadedDocument:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_MD_HEADING.finditer(raw))
    if not matches:
        body = raw.strip()
        title = title_hint
        sections = [Section(title, body)] if body else []
        return LoadedDocument(title, sections)
    blocks: list[tuple[int, str, str]] = []
    preamble = raw[: matches[0].start()].strip()
    if preamble:
        blocks.append((1, title_hint, preamble))
    for index, match in enumerate(matches):
        level = len(match.group(1))
        heading = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        blocks.append((level, heading, raw[start:end].strip()))
    title = next((heading for level, heading, _ in blocks if level == 1), title_hint)
    return LoadedDocument(title, _with_paths(blocks))


def load_html(raw: str, title_hint: str) -> LoadedDocument:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    headings = soup.find_all(["h1", "h2", "h3"])
    if not headings:
        text = soup.get_text("\n", strip=True)
        title = title_hint
        return LoadedDocument(title, [Section(title, text)] if text else [])
    blocks: list[tuple[int, str, str]] = []
    for heading in headings:
        level = int(heading.name[1])
        name = heading.get_text(" ", strip=True)
        parts: list[str] = []
        for sibling in heading.next_siblings:
            name_attr = getattr(sibling, "name", None)
            if name_attr in {"h1", "h2", "h3"}:
                break
            if name_attr in {"script", "style"}:
                continue
            if hasattr(sibling, "get_text"):
                text = sibling.get_text("\n", strip=True)
            else:
                text = str(sibling).strip()
            if text:
                parts.append(text)
        blocks.append((level, name, "\n\n".join(parts).strip()))
    title = next((name for level, name, _ in blocks if level == 1), title_hint)
    return LoadedDocument(title, _with_paths(blocks))


def load_docx(path: Path, title_hint: str) -> LoadedDocument:
    from docx import Document

    document = Document(str(path))
    blocks: list[tuple[int, str, str]] = []
    current_level = 1
    current_heading = title_hint
    parts: list[str] = []
    seen_heading = False

    def flush() -> None:
        body = "\n\n".join(parts).strip()
        if seen_heading or body:
            blocks.append((current_level, current_heading, body))

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style is not None else ""
        if style_name.startswith("Heading"):
            if seen_heading or parts:
                flush()
            seen_heading = True
            digits = "".join(char for char in style_name if char.isdigit())
            current_level = int(digits) if digits else 1
            current_heading = text
            parts = []
        else:
            parts.append(text)
    if seen_heading or parts:
        flush()
    title = next((heading for level, heading, _ in blocks if level == 1), title_hint)
    return LoadedDocument(title, _with_paths(blocks))


def load_pdf(path: Path, title_hint: str) -> LoadedDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    raw = "\n".join((page.extract_text() or "") for page in reader.pages)
    return load_plain_with_headings(raw, title_hint)


def load_plain_with_headings(raw: str, title_hint: str) -> LoadedDocument:
    lines = [line.strip() for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    sections: list[Section] = []
    heading = title_hint
    body: list[str] = []
    seen_heading = False

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(Section(heading, text))

    for line in lines:
        if not line:
            continue
        if _looks_like_heading(line):
            if seen_heading or body:
                flush()
            heading = line
            body = []
            seen_heading = True
        else:
            body.append(line)
    if seen_heading or body:
        flush()
    title = sections[0].heading if sections else title_hint
    return LoadedDocument(title, sections)


def _with_paths(blocks: list[tuple[int, str, str]]) -> list[Section]:
    stack: list[tuple[int, str]] = []
    sections: list[Section] = []
    for level, heading, body in blocks:
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        if not body.strip():
            continue
        path = " / ".join(name for _, name in stack)
        sections.append(Section(path, body.strip()))
    return sections


def _looks_like_heading(line: str) -> bool:
    """Short title line. PDF text has no heading style, so this is a guess.

    Wrapped body lines in the sample PDF either run past 40 characters or
    start with a lowercase word. "Lost badge" is a heading even though the
    second word is not capitalised.
    """
    if not line or len(line) > 40 or line[-1] in ".,:;":
        return False
    words = line.split()
    if not words or len(words) > 6 or not words[0][:1].isupper():
        return False
    letters = [word for word in words if any(char.isalpha() for char in word)]
    if not letters:
        return False
    if len(letters) <= 3:
        return True
    titled = sum(1 for word in letters if word[0].isupper())
    return titled / len(letters) >= 0.6
