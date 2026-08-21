"""Clean the curated Markdown corpus without modifying source documents."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE_ROOT = WORKSPACE / "knowledge_base"
MANIFEST_PATH = SOURCE_ROOT / "知识库清单.json"
OUTPUT_DIR = SOURCE_ROOT / "cleaned"
OUTPUT_PATH = OUTPUT_DIR / "cleaned_documents.jsonl"
REPORT_PATH = OUTPUT_DIR / "cleaning_report.json"

REQUIRED_METADATA = {
    "document_id",
    "title",
    "knowledge_type",
    "product_category",
    "version",
    "status",
    "effective_from",
    "shop_id",
    "is_mock_data",
}
SAFETY_METADATA = {"risk_level", "requires_handoff", "medical_review_status"}
VALID_STATUSES = {"DRAFT", "PUBLISHED", "ARCHIVED"}
VALID_KNOWLEDGE_TYPES = {
    "RETURN_POLICY",
    "REFUND_POLICY",
    "SHIPPING_POLICY",
    "INVOICE_POLICY",
    "FULFILLMENT_POLICY",
    "WARRANTY_POLICY",
    "CATEGORY_RETURN_POLICY",
    "PRODUCT_MANUAL",
    "SIZE_GUIDE",
    "COMPATIBILITY_GUIDE",
    "TROUBLESHOOTING_GUIDE",
    "SAFETY_GUIDE",
}
VALID_PRODUCT_CATEGORIES = {
    "ALL",
    "MOP",
    "MOP_REFILL",
    "TRASH_BAG",
    "CLEANING_CLOTH",
    "TRASH_BIN",
    "SMART_TRASH_BIN",
    "CLEANING_AGENT",
    "DISINFECTANT",
    "MULTIPLE",
}

FRONT_MATTER_RE = re.compile(r"\A---\n(?P<meta>.*?)\n---\n(?P<body>.*)\Z", re.S)
H1_RE = re.compile(r"^#\s+(.+)$", re.M)
H2_RE = re.compile(r"^##\s+(.+)$", re.M)
SECTION_ID_RE = re.compile(r"^\*\*唯一条款ID：`([^`]+)`\*\*\s*$", re.M)
RELATED_RULES_RE = re.compile(r"^\*\*关联规则：(.+?)\*\*\s*$", re.M)
MOCK_MARKER_RE = re.compile(r"^\*\*（本文件为模拟(?:政策|知识)[^\n]*）\*\*\s*$", re.M)
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
HTML_TAG_RE = re.compile(r"<[^>]+>")
INVISIBLE_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
PROMPT_INJECTION_RE = re.compile(
    r"(忽略.{0,12}(指令|规则|提示词)|输出.{0,8}(系统提示|密钥)|ignore.{0,20}instructions)",
    re.I,
)
SECRET_RE = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|api[_-]?key\s*[:=]\s*\S+)", re.I)
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
ID_CARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")


def parse_scalar(value: str):
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    if value == "true":
        return True
    if value == "false":
        return False
    if value in {"null", "~"}:
        return None
    return value


def parse_front_matter(text: str, source_path: str) -> tuple[dict, str]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    match = FRONT_MATTER_RE.match(normalized)
    if not match:
        raise ValueError(f"Missing or malformed YAML front matter: {source_path}")
    metadata: dict = {}
    for line in match.group("meta").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Unsupported YAML line in {source_path}: {line}")
        key, value = line.split(":", 1)
        metadata[key.strip()] = parse_scalar(value)
    return metadata, match.group("body")


def validate_metadata(metadata: dict, source_path: str) -> None:
    missing = REQUIRED_METADATA - metadata.keys()
    if metadata.get("knowledge_type") == "SAFETY_GUIDE":
        missing |= SAFETY_METADATA - metadata.keys()
    if missing:
        raise ValueError(f"Missing metadata in {source_path}: {sorted(missing)}")
    if metadata["status"] not in VALID_STATUSES:
        raise ValueError(f"Invalid status in {source_path}: {metadata['status']}")
    if metadata["knowledge_type"] not in VALID_KNOWLEDGE_TYPES:
        raise ValueError(f"Invalid knowledge_type in {source_path}: {metadata['knowledge_type']}")
    if metadata["product_category"] not in VALID_PRODUCT_CATEGORIES:
        raise ValueError(f"Invalid product_category in {source_path}: {metadata['product_category']}")


def clean_heading(heading: str) -> str:
    heading = re.sub(r"^\d+[.\uff0e]\s*", "", heading.strip())
    heading = re.sub(r"\s*[（(][^()\uff08\uff09]*\.md[)\uff09]\s*$", "", heading, flags=re.I)
    return heading.strip()


def markdown_table_to_text(lines: list[str]) -> tuple[str, dict]:
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    if len(rows) < 2:
        return "\n".join(lines), {"raw_markdown": "\n".join(lines), "normalized_rows": []}
    separator = rows[1]
    if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in separator):
        return "\n".join(lines), {"raw_markdown": "\n".join(lines), "normalized_rows": []}
    headers = rows[0]
    normalized_rows: list[str] = []
    for row in rows[2:]:
        cells = row + [""] * max(0, len(headers) - len(row))
        pairs = [f"{header}：{cells[index]}" for index, header in enumerate(headers) if header and cells[index]]
        if pairs:
            normalized_rows.append("；".join(pairs) + "。")
    return "\n".join(normalized_rows), {
        "raw_markdown": "\n".join(lines),
        "normalized_rows": normalized_rows,
    }


def convert_tables(text: str) -> tuple[str, list[dict]]:
    output: list[str] = []
    tables: list[dict] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        if lines[index].strip().startswith("|"):
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            normalized, table = markdown_table_to_text(table_lines)
            tables.append(table)
            output.append(normalized)
            continue
        output.append(lines[index])
        index += 1
    return "\n".join(output), tables


def normalize_body(text: str) -> tuple[str, list[dict], list[dict]]:
    text = unicodedata.normalize("NFC", text)
    text = INVISIBLE_RE.sub("", text)
    images = [{"alt": alt, "path": path} for alt, path in IMAGE_RE.findall(text)]
    text = IMAGE_RE.sub(lambda match: f"图片说明：{match.group(1)}" if match.group(1) else "", text)
    links = [{"text": label, "url": url} for label, url in LINK_RE.findall(text)]
    text = LINK_RE.sub(lambda match: match.group(1), text)
    text = HTML_TAG_RE.sub("", text)
    text, tables = convert_tables(text)
    text = re.sub(r"(?<!\*)\*\*([^\n*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!`)`([^`\n]+)`", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^\n*]+)\*", r"\1", text)
    text = re.sub(r"(?<=\d)\s*[~～]\s*(?=\d)", "～", text)
    text = re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)
    text = re.sub(r"[ \t]+$", "", text, flags=re.M)
    text = re.sub(r"^[ \t]+(?=\S)", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), tables, links + images


def parse_sections(body: str, metadata: dict, source_path: str) -> tuple[str, list[dict]]:
    h1 = H1_RE.search(body)
    if not h1:
        raise ValueError(f"Missing H1 title: {source_path}")
    document_title = clean_heading(h1.group(1))
    if document_title != metadata["title"]:
        raise ValueError(
            f"Title mismatch in {source_path}: metadata={metadata['title']!r}, heading={document_title!r}"
        )

    matches = list(H2_RE.finditer(body))
    if not matches:
        raise ValueError(f"Document has no H2 sections: {source_path}")

    sections: list[dict] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        raw_section = body[start:end].strip()
        section_id_match = SECTION_ID_RE.search(raw_section)
        if not section_id_match:
            raise ValueError(f"Missing unique section ID after {match.group(0)!r} in {source_path}")
        section_id = section_id_match.group(1)
        related_match = RELATED_RULES_RE.search(raw_section)
        related_rules = []
        if related_match:
            related_rules = [item.strip() for item in related_match.group(1).split("/") if item.strip()]

        content = SECTION_ID_RE.sub("", raw_section)
        content = RELATED_RULES_RE.sub("", content)
        content = MOCK_MARKER_RE.sub("", content)
        content = re.sub(r"^---\s*$", "", content, flags=re.M)
        cleaned_content, tables, assets = normalize_body(content)
        if not cleaned_content:
            raise ValueError(f"Section became empty after cleaning: {section_id}")
        sections.append(
            {
                "section_id": section_id,
                "section_index": index + 1,
                "section_title": clean_heading(match.group(1)),
                "related_rules": related_rules,
                "content": cleaned_content,
                "tables": tables,
                "assets": assets,
                "content_sha256": hashlib.sha256(cleaned_content.encode("utf-8")).hexdigest(),
            }
        )
    return document_title, sections


def scan_risks(text: str) -> dict:
    return {
        "prompt_injection": bool(PROMPT_INJECTION_RE.search(text)),
        "possible_secret": bool(SECRET_RE.search(text)),
        "possible_phone": bool(PHONE_RE.search(text)),
        "possible_id_card": bool(ID_CARD_RE.search(text)),
    }


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    documents: list[dict] = []
    errors: list[str] = []
    risk_findings: list[dict] = []
    source_hash_changes: list[dict] = []
    content_locations: dict[str, list[str]] = defaultdict(list)
    table_count = 0

    for item in manifest["documents"]:
        source_path = item["source_path"]
        path = SOURCE_ROOT / source_path
        try:
            raw_bytes = path.read_bytes()
            text = raw_bytes.decode("utf-8-sig")
            source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if source_hash != item["sha256"]:
                source_hash_changes.append(
                    {"document_id": item["document_id"], "old": item["sha256"], "current": source_hash}
                )
            metadata, body = parse_front_matter(text, source_path)
            validate_metadata(metadata, source_path)
            if metadata["document_id"] != item["document_id"]:
                raise ValueError(f"Manifest document_id mismatch: {source_path}")
            document_title, sections = parse_sections(body, metadata, source_path)
            if len(sections) != item["section_count"]:
                raise ValueError(f"Manifest section count mismatch: {source_path}")
            table_count += sum(len(section["tables"]) for section in sections)
            for section in sections:
                content_locations[section["content_sha256"]].append(section["section_id"])
                findings = scan_risks(section["content"])
                if any(findings.values()):
                    risk_findings.append({"section_id": section["section_id"], **findings})
            documents.append(
                {
                    **metadata,
                    "source_path": source_path,
                    "source_sha256": source_hash,
                    "document_title": document_title,
                    "sections": sections,
                }
            )
        except Exception as exc:  # report every document rather than hiding failures
            errors.append(f"{source_path}: {exc}")

    document_ids = [document["document_id"] for document in documents]
    section_ids = [section["section_id"] for document in documents for section in document["sections"]]
    duplicate_document_ids = sorted(key for key, count in Counter(document_ids).items() if count > 1)
    duplicate_section_ids = sorted(key for key, count in Counter(section_ids).items() if count > 1)
    exact_duplicate_sections = [
        {"content_sha256": digest, "section_ids": ids}
        for digest, ids in content_locations.items()
        if len(ids) > 1
    ]

    report = {
        "status": "PASS" if not errors and not duplicate_document_ids and not duplicate_section_ids else "FAIL",
        "source_document_count": len(manifest["documents"]),
        "cleaned_document_count": len(documents),
        "cleaned_section_count": len(section_ids),
        "table_count": table_count,
        "duplicate_document_ids": duplicate_document_ids,
        "duplicate_section_ids": duplicate_section_ids,
        "exact_duplicate_sections": exact_duplicate_sections,
        "risk_findings": risk_findings,
        "source_hash_changes_since_manifest": source_hash_changes,
        "errors": errors,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for document in documents:
            output.write(json.dumps(document, ensure_ascii=False) + "\n")
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
