import re
import time
from pathlib import Path
from google import genai
from describe_chart import describe_image

INPUT_MD = Path("output_ch4_with_refs.md")
OUTPUT_MD = Path("output_ch4_final.md")

# Matches standard Markdown image links with either '/' or '\' Windows paths
IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
PICTURE_TEXT_RE = re.compile(
    r"<!-- Start of picture text -->.*?<!-- End of picture text -->",
    re.DOTALL,
)
HTML_TAGS_RE = re.compile(r"</?(?:mark|u)>")
# Strip external URLs while keeping link text (negative lookbehind protects ![](image) refs)
EXT_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(https?://[^)]+\)")


def format_blockquote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.splitlines())


def clean_markdown(text: str) -> str:
    text = PICTURE_TEXT_RE.sub("", text)
    text = HTML_TAGS_RE.sub("", text)
    text = EXT_LINK_RE.sub(r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def main() -> None:
    if not INPUT_MD.is_file():
        raise FileNotFoundError(f"Run extract_charts.py first: missing {INPUT_MD}")

    md_text = INPUT_MD.read_text(encoding="utf-8")
    matches = list(IMAGE_LINK_RE.finditer(md_text))
    print(f"Found {len(matches)} image reference(s) in {INPUT_MD}")

    captions: dict[str, str] = {}
    with genai.Client() as client:
        for i, match in enumerate(matches, start=1):
            raw_ref = match.group(1).strip()
            if raw_ref in captions:
                continue

            img_path = Path(raw_ref)
            if not img_path.is_file():
                print(f"[{i}/{len(matches)}] Missing file, keeping link: {raw_ref}")
                continue

            cache_path = img_path.with_suffix(".caption.md")
            if cache_path.is_file():
                print(f"[{i}/{len(matches)}] Cache hit: {cache_path.name}")
                captions[raw_ref] = cache_path.read_text(encoding="utf-8").strip()
                continue

            print(f"[{i}/{len(matches)}] Describing: {img_path.name}")
            text, used_model = describe_image(img_path, client)
            cache_path.write_text(text, encoding="utf-8")
            print(f"  -> saved {cache_path.name} (via {used_model})")
            captions[raw_ref] = text

            # Small pause to stay gentle on free-tier rate limits
            if i < len(matches):
                time.sleep(2)

    def replace_link(match: re.Match) -> str:
        raw_ref = match.group(1).strip()
        if raw_ref not in captions:
            return match.group(0)

        caption = captions[raw_ref]
        name = Path(raw_ref).name
        if caption == "SKIP_NON_DATA":
            return f"<!-- skipped non-data image: {name} -->"

        # Normalize to forward slashes so Markdown links stay portable
        portable_ref = Path(raw_ref).as_posix()
        return (
            f"![]({portable_ref})\n\n"
            f"> **[Chart Transcription: {name}]**\n"
            f"{format_blockquote(caption)}\n"
        )

    # Function replacement avoids regex backreference bugs with Windows '\' paths
    final_md = clean_markdown(IMAGE_LINK_RE.sub(replace_link, md_text))
    OUTPUT_MD.write_text(final_md, encoding="utf-8")
    print(f"\nDone! Saved {OUTPUT_MD} ({len(final_md):,} chars)")


if __name__ == "__main__":
    main()
