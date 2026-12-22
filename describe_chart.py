import base64
import sys
from pathlib import Path
from google import genai

if len(sys.argv) < 2:
    raise SystemExit("Usage: uv run --env-file .env describe_chart.py <path-to-png>")

image_path = Path(sys.argv[1])
if not image_path.is_file():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Fallback order of free-tier image-to-text models
MODELS = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
]

# transient error codes and markers that indicate a retry may succeed otherwise raise the exception
TRANSIENT_CODES = {429, 500, 502, 503, 504}
TRANSIENT_MARKERS = ("503", "429", "service_unavailable", "too_many_requests", "overloaded")


def is_transient_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in TRANSIENT_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in TRANSIENT_MARKERS)


prompt = (
    "Transcribe this chart or figure faithfully for a RAG knowledge base.\n"
    "Include:\n"
    "1. Figure title, subtitle, units, and time range (if visible).\n"
    "2. Chart type (bar, line, timeline, table, etc.).\n"
    "3. Exact data values/labels as a concise Markdown table or bullet list.\n"
    "4. Any source note or footnote visible inside the image.\n"
    "If a number is unreadable or missing, write 'unreadable' instead of guessing."
)

image_b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")

with genai.Client() as client:
    last_error = None
    for model in MODELS:
        print(f"[trying {model}]", file=sys.stderr)
        try:
            interaction = client.interactions.create(
                model=model,
                input=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "data": image_b64,
                        "mime_type": "image/png",
                    },
                ],
            )
            print(f"[answered by {model}]\n", file=sys.stderr)
            print(interaction.output_text)                      # prints the chart description to the terminal
            break
        except Exception as exc:
            if not is_transient_error(exc):
                raise
            print(f"[{model} unavailable, trying next: {exc}]", file=sys.stderr)
            last_error = exc
    else:
        raise RuntimeError(f"All fallback models failed. Last error: {last_error}")
