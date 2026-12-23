import re
import sys
from pathlib import Path

from google import genai

from describe_chart import MODELS, is_transient_error
from search_baseline import build_or_load_index, load_searchable_chunks, search

TOP_K = 3
ABSTAIN_TEXT = "I cannot answer this from the provided documents."

# Job description handed to the model before every question
SYSTEM_INSTRUCTION = (
    "You are a strict research assistant answering ONLY from the provided numbered sources.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact bracket number, e.g. [1] or [1, 2].\n"
    "2. Do NOT use outside knowledge, guess unlabeled chart values, or extrapolate.\n"
    f"3. If the provided sources do not contain the exact fact requested, reply with ONLY:\n{ABSTAIN_TEXT}\n"
    "4. Keep answers concise (1-3 sentences)."
)

# Pattern 1: catches weird full-width brackets like 【1】 or 【1, 2】
FULLWIDTH_CITE_RE = re.compile(r"【(\d+(?:\s*,\s*\d+)*)】")
# Pattern 2: catches [1] or [1, 2], skipping Markdown links like [1](https://...)
NUMERIC_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


def format_context(hits: list[tuple[float, dict]]) -> str:
    """Turn the top search hits into clearly numbered [1], [2], [3] source blocks."""
    blocks = []
    for idx, (_score, chunk) in enumerate(hits, start=1):
        img_note = f" | chart_image={chunk['image_path']}" if chunk["image_path"] else ""
        blocks.append(
            f"[{idx}] id={chunk['id']} | type={chunk['chunk_type']} | "
            f"page={chunk['report_page']}{img_note}\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def clean_citations(text: str, max_n: int) -> tuple[str, list[int], list[int]]:
    """Normalize 【n】 brackets and remove any citation outside 1..max_n."""
    normalized = FULLWIDTH_CITE_RE.sub(r"[\1]", text)
    valid: set[int] = set()
    stripped: set[int] = set()

    def repl(match: re.Match) -> str:
        # Handle both single citations [1] and grouped ones [1, 2]
        nums = [int(part.strip()) for part in match.group(1).split(",")]
        kept = []
        for n in nums:
            if 1 <= n <= max_n:
                valid.add(n)
                kept.append(str(n))
            else:
                stripped.add(n)
        return f"[{', '.join(kept)}]" if kept else ""

    cleaned = NUMERIC_CITE_RE.sub(repl, normalized)
    # Tidy up spaces left behind if a fake citation was deleted (keep line breaks)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, sorted(valid), sorted(stripped)


def classify_badge(answer: str, valid_citations: list[int]) -> str:
    """Give every answer a quick trust label."""
    if ABSTAIN_TEXT.lower() in answer.lower():
        return "Abstained"
    if valid_citations:
        return "Document"
    return "Uncited"


def generate_with_fallback(client: genai.Client, prompt: str) -> tuple[str, str]:
    """Ask Gemini for an answer, moving to the next model on temporary outages."""
    last_error = None
    for model in MODELS:
        print(f"  [trying {model}...]", file=sys.stderr)
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=SYSTEM_INSTRUCTION,
                input=prompt,
                generation_config={
                    "thinking_level": "low",
                    "max_output_tokens": 1024,  # Shared budget for thinking + answer
                },
                store=False,  # One-shot Q&A: don't save on Google's servers
                timeout=45,   # Give up after 45s so fallback can take over
            )
            text = (interaction.output_text or "").strip()
            if not text:
                raise RuntimeError(f"{model} returned empty output")
            return text, model
        except Exception as exc:
            if not is_transient_error(exc):
                raise
            short_err = str(exc).splitlines()[0][:120]
            print(f"  [{model} failed, trying next: {short_err}]", file=sys.stderr)
            last_error = exc
    raise RuntimeError(f"All fallback models failed: {last_error}")


def answer_question(
    query: str,
    chunks_by_id: dict[str, dict],
    ids: list[str],
    vectors,
    client: genai.Client,
) -> None:
    """Search -> paste top cards -> generate -> clean citations -> print result."""
    hits = search(query, chunks_by_id, ids, vectors, client, top_k=TOP_K)
    prompt = f"Sources:\n\n{format_context(hits)}\n\nQuestion: {query}"

    raw_answer, used_model = generate_with_fallback(client, prompt)
    cleaned, valid_cites, stripped_cites = clean_citations(raw_answer, len(hits))
    badge = classify_badge(cleaned, valid_cites)

    print(f"\nQ: {query}")
    print("=" * 72)
    print(f"Badge: [{badge}] | Model: {used_model}")
    if stripped_cites:
        print(f"Stripped invalid citation(s): {stripped_cites}")
    print(f"\n{cleaned}\n")

    if valid_cites:
        print("Referenced sources:")
        for idx in valid_cites:
            score, chunk = hits[idx - 1]
            img = f" | img={Path(chunk['image_path']).name}" if chunk["image_path"] else ""
            print(
                f"  [{idx}] {chunk['id']} (p.{chunk['report_page']}, "
                f"{chunk['chunk_type']}, score={score:.4f}){img}"
            )


def main() -> None:
    chunks = load_searchable_chunks()
    chunks_by_id = {c["id"]: c for c in chunks}

    # Pass a custom question on the command line, or run the 4 test questions
    queries = (
        [" ".join(sys.argv[1:])]
        if len(sys.argv) > 1
        else [
            "How many newly funded generative AI companies were there in 2025?",
            "How much did OpenAI pay to acquire Jony Ive's startup IO?",
            "What happened to employment for software developers ages 22 to 25?",
            "What was Anthropic's annual compute spend in 2025?",  # Not in pp. 1–10!
        ]
    )

    with genai.Client() as client:
        ids, vectors = build_or_load_index(chunks, client)
        for q in queries:
            answer_question(q, chunks_by_id, ids, vectors, client)


if __name__ == "__main__":
    main()


# to try custom queries, run the script with a specific question:
# uv run --env-file .env answer_baseline.py "What was global corporate AI investment in 2025?"