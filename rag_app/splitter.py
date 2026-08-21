import re

from rag_app.schemas import SourceDocument, TextChunk


HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$")


def _sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, str]] = []
    title: str | None = None
    buffer: list[str] = []

    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match:
            if buffer:
                sections.append((title, "\n".join(buffer).strip()))
            title = match.group(2).strip()
            buffer = []
        else:
            buffer.append(line)

    if buffer:
        sections.append((title, "\n".join(buffer).strip()))
    return [(heading, body) for heading, body in sections if body]


def _split_long_section(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    pieces: list[str] = []
    start = 0
    separators = ("\n\n", "\n", "。", "！", "？", "；")
    while start < len(text):
        target_end = min(start + chunk_size, len(text))
        end = target_end
        if target_end < len(text):
            window = text[start:target_end]
            best = max(window.rfind(separator) for separator in separators)
            if best >= chunk_size // 2:
                end = start + best + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def split_document(
    document: SourceDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[TextChunk] = []
    for section_title, body in _sections(document.content):
        for content in _split_long_section(body, chunk_size, chunk_overlap):
            chunks.append(
                TextChunk(
                    content=content,
                    chunk_index=len(chunks),
                    section_title=section_title,
                    metadata={"document_title": document.title},
                )
            )
    return chunks
