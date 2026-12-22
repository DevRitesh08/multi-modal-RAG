from pathlib import Path
import pymupdf

pdf_path = Path("data/chapter_4_economy.pdf")
images_dir = Path("data/images")
images_dir.mkdir(parents=True, exist_ok=True)

with pymupdf.open(pdf_path) as doc:
    sample_pages = list(range(min(10, doc.page_count)))

    md_text = doc.to_markdown(
        pages=sample_pages,
        page_separators=True,
        write_images=True,          # Write embedded images to disk
        image_path=str(images_dir),
        image_format="png",
        dpi=200,  # Sharper axis labels/numbers than the 150 DPI default this is important for chart extraction
    )

Path("output_ch4_with_refs.md").write_text(md_text, encoding="utf-8")   # Save Markdown with explicit page boundaries and image references

# detect tables vs embedded raster images per page
for pno in sample_pages:
    page = doc[pno]
    tables = list(page.find_tables())
    images = doc.get_page_images(pno)
    print(
        f"PDF page {pno + 1:2d}: "
        f"{len(tables)} table(s), {len(images)} embedded image(s)"
    )

saved = sorted(images_dir.glob("*.png"))
print(f"Saved {len(saved)} PNG(s) to {images_dir}")
for img in saved:
    print(f" - {img.name} ({img.stat().st_size / 1024:.1f} KB)")
