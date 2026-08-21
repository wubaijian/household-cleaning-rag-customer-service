from pathlib import Path

from pypdf import PdfReader

from rag_app.schemas import SourceDocument


SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
    cleaned: list[str] = []
    previous_blank = False
    for line in lines:
        is_blank = not line
        if is_blank and previous_blank:
            continue
        cleaned.append(line)
        previous_blank = is_blank
    return "\n".join(cleaned).strip()


def load_source_file(
    path: Path,
    *,
    title: str | None = None,
    version: str = "1.0",
    shop_id: str = "default",
) -> SourceDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {suffix}")

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        raw_content = "\n\n".join(pages)
    else:
        raw_content = path.read_text(encoding="utf-8")

    content = normalize_text(raw_content)
    if not content:
        raise ValueError(f"Document is empty after parsing: {path}")

    return SourceDocument(
        title=title or path.stem,
        source_name=path.name,
        content=content,
        version=version,
        shop_id=shop_id,
    )
