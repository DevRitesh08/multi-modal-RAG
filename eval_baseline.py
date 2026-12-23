import json
import re
import time
from collections import defaultdict
from pathlib import Path

from google import genai

from answer_baseline import (
    TOP_K,
    classify_badge,
    clean_citations,
    format_context,
    generate_with_fallback,
)
from search_baseline import build_or_load_index, load_searchable_chunks, search

GOLDEN_PATH = Path("evals/golden_set.json")
RESULTS_PATH = Path("evals/results/baseline_results.json")


def normalize_text(text: str) -> str:
    """Lowercase and remove commas inside numbers so '3,499' matches '3499'."""
    return re.sub(r",(?=\d)", "", text.lower())


def check_retrieval(hits: list[tuple[float, dict]], case: dict) -> bool | None:
    """Check if the expected page + chunk type landed inside the top-K hits."""
    if case["expected_page"] is None:
        return None  # Not applicable for trap/unanswerable questions
    for _score, chunk in hits:
        page_ok = chunk["report_page"] == case["expected_page"]
        type_ok = case["expected_type"] is None or chunk["chunk_type"] == case["expected_type"]
        if page_ok and type_ok:
            return True
    return False


def main() -> None:
    if not GOLDEN_PATH.is_file():
        raise FileNotFoundError(f"Missing answer key: {GOLDEN_PATH}")

    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    chunks = load_searchable_chunks()
    chunks_by_id = {c["id"]: c for c in chunks}

    results: list[dict] = []

    with genai.Client() as client:
        ids, vectors = build_or_load_index(chunks, client)

        for i, case in enumerate(cases, start=1):
            print(f"[{i}/{len(cases)}] {case['id']} ({case['category']}): {case['question']}")
            hits = search(case["question"], chunks_by_id, ids, vectors, client, top_k=TOP_K)
            hit_ok = check_retrieval(hits, case)
            hit_pages = [f"p.{c['report_page']}({c['chunk_type']})" for _, c in hits]

            prompt = f"Sources:\n\n{format_context(hits)}\n\nQuestion: {case['question']}"
            try:
                raw_answer, used_model = generate_with_fallback(client, prompt)
                cleaned, valid_cites, stripped_cites = clean_citations(raw_answer, len(hits))
                badge = classify_badge(cleaned, valid_cites)
            except Exception as exc:
                cleaned = f"ERROR: {exc}"
                used_model = "none"
                stripped_cites = []
                badge = "Error"

            norm_ans = normalize_text(cleaned)
            missing = [
                kw for kw in case["must_contain"] if normalize_text(kw) not in norm_ans
            ]
            badge_ok = badge == case["expected_badge"]
            passed = badge_ok and not missing

            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "question": case["question"],
                    "passed": passed,
                    "retrieval_hit_at_3": hit_ok,
                    "retrieved_top_3": hit_pages,
                    "expected_badge": case["expected_badge"],
                    "actual_badge": badge,
                    "missing_keywords": missing,
                    "stripped_citations": stripped_cites,
                    "model": used_model,
                    "answer": cleaned,
                }
            )

            status = "PASS" if passed else "FAIL"
            ret_label = "—" if hit_ok is None else ("HIT" if hit_ok else "MISS")
            print(f"    -> {status} | retrieval={ret_label} | badge={badge} | model={used_model}")

            # Gentle pause so we don't spam free-tier requests-per-minute limits
            if i < len(cases):
                time.sleep(2)

    # Save full details for later "before vs after" comparison
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Summary numbers
    total = len(results)
    total_pass = sum(r["passed"] for r in results)
    in_scope = [r for r in results if r["retrieval_hit_at_3"] is not None]
    hits_count = sum(r["retrieval_hit_at_3"] for r in in_scope)

    print("\n" + "=" * 72)
    print(f"BASELINE SCORECARD: {total_pass}/{total} passed ({total_pass / total:.0%})")
    print(f"Retrieval Hit@{TOP_K} (in-scope): {hits_count}/{len(in_scope)}")
    print("=" * 72)

    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r["passed"])
    for cat, flags in by_cat.items():
        print(f"  {cat:8s}: {sum(flags)}/{len(flags)}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\nFAILED CASES (read these to find what to improve next):")
        for r in failures:
            print(f"\n  [{r['id']}] ({r['category']}) {r['question']}")
            print(f"    Expected badge: {r['expected_badge']} | Got: {r['actual_badge']}")
            if r["missing_keywords"]:
                print(f"    Missing: {r['missing_keywords']}")
            print(f"    Top-3 retrieved: {r['retrieved_top_3']}")
            print(f"    Actual answer: {r['answer']}")

    print(f"\nSaved detailed results -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
