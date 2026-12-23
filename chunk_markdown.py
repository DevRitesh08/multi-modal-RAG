import json
import re
from pathlib import Path

INPUT_MD = Path("output_ch4_final.md")
OUTPUT_JSON = Path("data/chunks.json")
MAX_CHARS = 1200

PAGE_SPLIT_RE = re.compile(r"--- end of page\.page_number=(\d+) ---")
RUNNING_HEADER_RE = re.compile(r"AI INDEX REPORT 2026\s*$", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
IMAGE_RE = re.compile(r"^!\[[^\]]*\]\(([^)]+)\)$")
FIGURE_LABEL_RE = re.compile(r"^\*\*Figure\s+[\d.]+\*\*$")
HTML_COMMENT_RE = re.compile(r"^<!--.*-->$")


def strip_bold(text: str) -> str:
    return text.replace("**", "").strip()


def split_large_table(table_text: str, max_chars: int) -> list[str]:
    """Keep tables intact; repeat headers only for real multi-column tables."""
    cleaned = table_text.replace("<br>", " ")
    if len(cleaned) <= max_chars:
        return [cleaned]

    lines = [ln for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) < 3:
        return [cleaned]

    # Count columns from the first row (e.g., "| a | b |" -> 2 columns)
    col_count = lines[0].count("|") - 1
    repeat_header = col_count >= 2 and len(lines[0]) < 120

    if repeat_header:
        header = "\n".join(lines[:2])
        rows = lines[2:]
        current = [header]
        current_len = len(header)
    else:
        # 1-column layout box (like a timeline): drop the "|---|" separator and outer pipes
        header = ""
        rows = [ln.strip("|").strip() for ln in [lines[0], *lines[2:]]]
        current = []
        current_len = 0

    chunks: list[str] = []
    for row in rows:
        has_data = len(current) > 1 if repeat_header else bool(current)
        if has_data and current_len + len(row) + 1 > max_chars:
            chunks.append("\n".join(current))
            current = [header, row] if repeat_header else [row]
            current_len = sum(len(x) + 1 for x in current)
        else:
            current.append(row)
            current_len += len(row) + 1

    has_remaining = len(current) > 1 if repeat_header else bool(current)
    if has_remaining:
        chunks.append("\n".join(current))

    return chunks


def parse_page_blocks(page_text: str) -> tuple[int | None, list[dict]]:
    """Strip running headers/footer page number and group lines into typed blocks."""
    raw_lines = [ln.rstrip() for ln in page_text.splitlines()]

    while raw_lines and not raw_lines[0].strip():
        raw_lines.pop(0)
    while raw_lines and not raw_lines[-1].strip():
        raw_lines.pop()

    report_page = None
    if raw_lines and raw_lines[-1].strip().isdigit():
        report_page = int(raw_lines.pop().strip())

    lines = [
        ln
        for ln in raw_lines
        if not RUNNING_HEADER_RE.search(ln.strip())
        and not HTML_COMMENT_RE.match(ln.strip())
    ]

    blocks: list[dict] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue

        # 1. Chart block: ![](path) + all following '>' transcription lines
        img_match = IMAGE_RE.match(line)
        if img_match:
            img_path = img_match.group(1).strip()
            i += 1
            quote_lines: list[str] = []
            while i < len(lines):
                stripped = lines[i].strip()
                if stripped.startswith(">"):
                    quote_lines.append(stripped.lstrip(">").lstrip())
                    i += 1
                elif not stripped and not quote_lines:
                    i += 1
                else:
                    break
            blocks.append(
                {
                    "type": "chart",
                    "text": "\n".join(quote_lines).strip(),
                    "image_path": img_path,
                }
            )
            continue

        # 2. Markdown table block
        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            blocks.append({"type": "table", "text": "\n".join(table_lines)})
            continue

        # 3. Heading block
        h_match = HEADING_RE.match(line)
        if h_match:
            blocks.append(
                {
                    "type": "heading",
                    "level": len(h_match.group(1)),
                    "text": strip_bold(h_match.group(2)),
                    "raw": line,
                }
            )
            i += 1
            continue

        # 4. Paragraph / bullet block
        para_lines = []
        while i < len(lines):
            stripped = lines[i].strip()
            if (
                not stripped
                or IMAGE_RE.match(stripped)
                or stripped.startswith("|")
                or HEADING_RE.match(stripped)
            ):
                break
            para_lines.append(stripped)
            i += 1
        blocks.append({"type": "text", "text": "\n".join(para_lines)})

    return report_page, blocks


def attach_chart_context(blocks: list[dict]) -> list[dict]:
    """Bind external chart titles (above) and Figure labels (below) to chart blocks."""
    merged: list[dict] = []
    i = 0
    while i < len(blocks):
        blk = blocks[i]
        if blk["type"] == "chart":
            parts = []
            if merged:
                prev = merged[-1]
                prev_text = strip_bold(prev["text"])
                is_chart_title = (
                    (prev["type"] == "heading" and prev["level"] >= 5)
                    or (
                        prev["type"] == "text"
                        and len(prev_text) < 140
                        and not prev_text.endswith(".")
                    )
                )
                if is_chart_title:
                    merged.pop()
                    parts.append(f"Chart Title: {prev_text}")

            parts.append(blk["text"])

            j = i + 1
            fig_labels = []
            while j < len(blocks) and blocks[j]["type"] == "text":
                if FIGURE_LABEL_RE.match(blocks[j]["text"].strip()):
                    fig_labels.append(strip_bold(blocks[j]["text"]))
                    j += 1
                else:
                    break
            if fig_labels:
                parts.append("Figures: " + ", ".join(fig_labels))

            merged.append(
                {
                    "type": "chart",
                    "text": "\n\n".join(parts),
                    "image_path": blk["image_path"],
                }
            )
            i = j
        else:
            merged.append(blk)
            i += 1
    return merged


def build_chunks(md_text: str) -> list[dict]:
    parts = PAGE_SPLIT_RE.split(md_text)
    chunks: list[dict] = []
    current_section = "4 Economy"
    chunk_idx = 0

    def add_chunk(
        text: str,
        chunk_type: str,
        pdf_page: int,
        report_page: int | None,
        image_path: str | None = None,
    ) -> None:
        nonlocal chunk_idx
        chunk_idx += 1
        prefixed = f"[Section: {current_section} | Page {report_page or pdf_page}]\n{text.strip()}"
        chunks.append(
            {
                "id": f"ch4_c{chunk_idx:03d}",
                "chunk_type": chunk_type,
                "section": current_section,
                "pdf_page": pdf_page,
                "report_page": report_page,
                "image_path": image_path,
                "text": prefixed,
            }
        )

    for idx in range(0, len(parts) - 1, 2):
        page_body = parts[idx]
        pdf_page = int(parts[idx + 1])
        report_page, raw_blocks = parse_page_blocks(page_body)
        blocks = attach_chart_context(raw_blocks)

        text_buffer: list[str] = []
        buf_len = 0

        def flush_buffer() -> None:
            nonlocal text_buffer, buf_len
            if text_buffer:
                add_chunk("\n\n".join(text_buffer), "text", pdf_page, report_page)
                text_buffer = []
                buf_len = 0

        for blk in blocks:
            btype = blk["type"]
            if btype == "heading":
                flush_buffer()
                if not blk["text"].isdigit():
                    current_section = blk["text"]
            elif btype == "chart":
                flush_buffer()
                add_chunk(
                    blk["text"],
                    "chart",
                    pdf_page,
                    report_page,
                    image_path=blk["image_path"],
                )
            elif btype == "table":
                flush_buffer()
                is_toc = current_section.lower() == "contents"
                for sub_table in split_large_table(blk["text"], MAX_CHARS):
                    add_chunk(
                        sub_table,
                        "toc" if is_toc else "table",
                        pdf_page,
                        report_page,
                    )
            else:
                txt = blk["text"]
                # Skip standalone decorative year banners like "**2025**"
                if re.fullmatch(r"\d{4}", strip_bold(txt)):
                    continue
                if buf_len + len(txt) + 2 > MAX_CHARS and text_buffer:
                    flush_buffer()
                text_buffer.append(txt)
                buf_len += len(txt) + 2

        flush_buffer()

    return chunks


def main() -> None:
    if not INPUT_MD.is_file():
        raise FileNotFoundError(f"Run build_multimodal_md.py first: missing {INPUT_MD}")

    chunks = build_chunks(INPUT_MD.read_text(encoding="utf-8"))
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Created {len(chunks)} chunks -> {OUTPUT_JSON}\n")
    for c in chunks:
        preview = c["text"].splitlines()[1][:65] if len(c["text"].splitlines()) > 1 else ""
        img = f" | img={Path(c['image_path']).name}" if c["image_path"] else ""
        print(
            f"{c['id']} | {c['chunk_type']:5s} | p.{c['report_page']} | "
            f"{len(c['text']):4d} chars{img} | {preview}"
        )


if __name__ == "__main__":
    main()
