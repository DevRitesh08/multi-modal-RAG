from pathlib import Path
import pymupdf

pdf_path = Path("data/chapter_4_economy.pdf")
out_path = Path("output_ch4_sample.md")

with pymupdf.open(pdf_path) as doc:
    print(f"Total pages in PDF: {doc.page_count}")

    # 0-based page numbers
    sample_pages = list(range(min(10, doc.page_count)))

    # 1. Layout-aware Markdown with explicit page boundaries
    md_text = doc.to_markdown(pages=sample_pages, page_separators=True)
    out_path.write_text(md_text, encoding="utf-8")
    print(f"Saved {out_path} ({len(md_text):,} chars)")

    # 2. Quick diagnostic: detect tables vs embedded raster images per page
    for pno in sample_pages:
        page = doc[pno]
        tables = list(page.find_tables())
        images = doc.get_page_images(pno)
        print(
            f"PDF page {pno + 1:2d}: "
            f"{len(tables)} table(s), {len(images)} embedded image(s)"
        )
