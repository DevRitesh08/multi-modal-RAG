import base64
import sys
from pathlib import Path
from google import genai

# Fallback order of free-tier image-to-text models
MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]


# transient error codes and markers that indicate a retry may succeed otherwise raise the exception
TRANSIENT_CODES = {429, 500, 502, 503, 504}
TRANSIENT_MARKERS = (
    "503",
    "429",
    "service_unavailable",
    "too_many_requests",
    "overloaded",
    "timeout",
    "timed out",
    "interrupted",
)


def is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    if "timeout" in type(exc).__name__.lower():
        return True
    status = getattr(exc, "status_code", None)
    if status in TRANSIENT_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_MARKERS)



PROMPT = (
    "First decide whether this image contains data or informational graphics "
    "(chart, plot, diagram, infographic, timeline, or table).\n"
    "If it is purely decorative (cover art, photograph, background illustration, "
    "logo, or icon with no data/labels to query), reply with ONLY the exact text:\n"
    "SKIP_NON_DATA\n\n"
    "Otherwise, transcribe it faithfully for a RAG knowledge base with:\n"
    "1. Figure title, subtitle, units, and time range (if visible).\n"
    "2. Chart type (bar, stacked bar, line, timeline, table, etc.).\n"
    "3. Exact data values/labels as a concise Markdown table or bullet list.\n"
    "4. Any source note or footnote visible inside the image.\n"
    "Write 'not labeled' when a bar/segment has no number printed on it, "
    "and 'unreadable' only when a printed label is blurry or cut off. Never guess."
)

def is_transient_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in TRANSIENT_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_MARKERS)

def describe_image(image_path: Path, client: genai.Client) -> tuple[str, str]:
    """Return (transcription_text, model_name_used)."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    last_error = None

    for model in MODELS:
        print(f"  [trying {model}] {image_path.name}", file=sys.stderr)
        try:
            interaction = client.interactions.create(
                model=model,
                input=[
                    {"type": "text", "text": PROMPT},
                    {"type": "image", "data": image_b64, "mime_type": "image/png"},
                ],
            )
            text = (interaction.output_text or "").strip()
            if not text:
                raise RuntimeError(f"{model} returned empty output")
            return text, model
        except Exception as exc:
            if not is_transient_error(exc):
                raise
            print(f"  [{model} unavailable, trying next]", file=sys.stderr)
            last_error = exc

    raise RuntimeError(f"All fallback models failed for {image_path.name}: {last_error}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: uv run --env-file .env describe_chart.py <path-to-png>")

    with genai.Client() as client:
        text, used_model = describe_image(Path(sys.argv[1]), client)

    print(f"[answered by {used_model}]\n", file=sys.stderr)
    print(text)