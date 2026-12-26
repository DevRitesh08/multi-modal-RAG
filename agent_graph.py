import ast
import json
import operator
import re
import sys
from pathlib import Path
from typing import TypedDict

from google import genai
from langgraph.graph import END, START, StateGraph

from answer_baseline import (
    ABSTAIN_TEXT,
    TOP_K,
    classify_badge,
    clean_citations,
    format_context,
)
from describe_chart import MODELS, is_transient_error
from search_baseline import build_or_load_index, load_searchable_chunks, search

MAX_RETRIES = 1
MAX_TOTAL_CHUNKS = 6

GRADER_SYSTEM = (
    "You inspect retrieved PDF chunks to decide the next step for answering a question.\n"
    "Respond with ONLY a single JSON object (no extra text) using these keys:\n"
    '  "action": one of "rewrite", "calculate", "answer", "abstain"\n'
    '  "rewritten_query": short keyword-rich query (only if action is "rewrite", else "")\n'
    '  "math_expression": arithmetic using + - * / ( ) and plain numbers ONLY '
    '(only if action is "calculate", else "")\n'
    '  "reason": brief 1-sentence explanation\n\n'
    "Decision rules:\n"
    "1. Choose 'answer' if the sources explicitly contain the exact answer with no math needed.\n"
    "2. Choose 'calculate' ONLY when ALL exact input numbers are explicitly present in the sources "
    "and simple arithmetic (+, -, *, /) gives the answer.\n"
    "3. Choose 'rewrite' ONLY when retries_left > 0 and a needed exact fact or figure "
    "(for example a prior year's dollar total in a chart or table) is missing from the current chunks, "
    "even if a rounded percentage change is mentioned. Target chart/table titles and missing terms.\n"
    "4. Choose 'abstain' if a value is marked 'not labeled'/'unreadable', or the topic is not in the "
    "sources and retries_left == 0 (or rewriting would not help)."
)

ANSWER_SYSTEM = (
    "You are a strict research assistant answering ONLY from the provided numbered sources "
    "and any Verified Python calculation provided.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact bracket number, e.g. [1] or [1, 2].\n"
    "2. Do NOT use outside knowledge, guess unlabeled chart values, or do mental arithmetic.\n"
    "3. If a 'Verified Python calculation' line is provided, report that exact result and cite "
    "the source(s) containing the input numbers.\n"
    f"4. If the sources do not contain the exact fact requested, reply with ONLY:\n{ABSTAIN_TEXT}\n"
    "5. Keep answers concise (1-3 sentences)."
)

FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calc(expr: str) -> str:
    """Safely evaluate basic arithmetic (+ - * / parentheses) using ast, never eval()."""
    cleaned = expr.replace("$", "").replace(",", "").strip()
    if not cleaned:
        raise ValueError("Empty math expression")

    tree = ast.parse(cleaned, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY_OPS:
            return ALLOWED_UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BIN_OPS:
            return ALLOWED_BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        raise ValueError(f"Disallowed syntax in calculator: {type(node).__name__}")

    result = _eval(tree.body)
    formatted = f"{result:.4f}".rstrip("0").rstrip(".")
    if formatted == "-0":
        formatted = "0"
    return f"{cleaned} = {formatted}"


def parse_json_reply(raw: str) -> dict:
    """Strip optional ```json markdown fences and safely parse JSON."""
    cleaned = FENCE_RE.sub("", raw.strip()).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def call_gemini(client: genai.Client, system_instruction: str, prompt: str) -> tuple[str, str]:
    """Call Gemini Interactions API with transient-error fallback."""
    last_error = None
    for model in MODELS:
        print(f"  [trying {model}...]", file=sys.stderr)
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=system_instruction,
                input=prompt,
                generation_config={
                    "thinking_level": "low",
                    "max_output_tokens": 1024,
                },
                store=False,
                timeout=25,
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


# Shared "clipboard" passed through every node in the graph
class AgentState(TypedDict):
    question: str
    search_query: str
    hits: list[tuple[float, dict]]
    retries: int
    action: str
    math_expression: str
    calc_result: str
    answer: str
    valid_citations: list[int]
    stripped_citations: list[int]
    badge: str
    model: str
    trace: list[str]


def build_graph(
    client: genai.Client,
    chunks_by_id: dict[str, dict],
    ids: list[str],
    vectors,
):
    """Build and compile the LangGraph workflow once."""

    def retrieve_node(state: AgentState) -> dict:
        new_hits = search(
            state["search_query"], chunks_by_id, ids, vectors, client, top_k=TOP_K
        )
        # Keep prior clues plus newly found unique chunks (capped at MAX_TOTAL_CHUNKS)
        seen_ids = {c["id"] for _, c in state["hits"]}
        merged = list(state["hits"])
        for item in new_hits:
            if item[1]["id"] not in seen_ids:
                merged.append(item)
                seen_ids.add(item[1]["id"])
        merged = merged[-MAX_TOTAL_CHUNKS:]

        labels = [f"p.{c['report_page']}({c['chunk_type']})" for _, c in new_hits]
        step = f"retrieve('{state['search_query']}') -> {labels}"
        return {"hits": merged, "trace": [*state["trace"], step]}

    def grade_node(state: AgentState) -> dict:
        retries_left = MAX_RETRIES - state["retries"]
        prompt = (
            f"Question: {state['question']}\n"
            f"retries_left: {retries_left}\n\n"
            f"Retrieved Sources:\n\n{format_context(state['hits'])}"
        )
        raw, used_model = call_gemini(client, GRADER_SYSTEM, prompt)
        plan = parse_json_reply(raw)

        action = str(plan.get("action", "abstain")).strip().lower()
        rewritten = str(plan.get("rewritten_query", "")).strip()
        math_expr = str(plan.get("math_expression", "")).strip()
        reason = str(plan.get("reason", "no reason")).strip()

        # Hard Python safety checks so the LLM can never break loop limits
        if action not in {"rewrite", "calculate", "answer", "abstain"}:
            action, reason = "abstain", "invalid grader action"
        elif action == "rewrite" and (retries_left <= 0 or not rewritten):
            action, reason = "abstain", "no retries left or empty rewrite"
        elif action == "calculate" and not math_expr:
            action, reason = "abstain", "missing math expression"

        step = f"grade -> {action} ({reason})"
        return {
            "action": action,
            "search_query": rewritten if action == "rewrite" else state["search_query"],
            "math_expression": math_expr if action == "calculate" else "",
            "model": used_model,
            "trace": [*state["trace"], step],
        }

    def rewrite_node(state: AgentState) -> dict:
        next_retry = state["retries"] + 1
        step = f"rewrite #{next_retry}: '{state['search_query']}'"
        return {"retries": next_retry, "trace": [*state["trace"], step]}

    def calculate_node(state: AgentState) -> dict:
        try:
            calc_out = safe_calc(state["math_expression"])
            step = f"calculate -> {calc_out}"
        except Exception as exc:
            calc_out = ""
            step = f"calculate FAILED ({exc})"
        return {"calc_result": calc_out, "trace": [*state["trace"], step]}

    def answer_node(state: AgentState) -> dict:
        calc_block = (
            f"\n\nVerified Python calculation: {state['calc_result']}"
            if state["calc_result"]
            else ""
        )
        prompt = (
            f"Sources:\n\n{format_context(state['hits'])}"
            f"{calc_block}\n\nQuestion: {state['question']}"
        )
        raw, used_model = call_gemini(client, ANSWER_SYSTEM, prompt)
        cleaned, valid_cites, stripped_cites = clean_citations(raw, len(state["hits"]))
        badge = classify_badge(cleaned, valid_cites)
        step = f"answer -> [{badge}]"
        return {
            "answer": cleaned,
            "valid_citations": valid_cites,
            "stripped_citations": stripped_cites,
            "badge": badge,
            "model": used_model,
            "trace": [*state["trace"], step],
        }

    def abstain_node(state: AgentState) -> dict:
        return {
            "answer": ABSTAIN_TEXT,
            "valid_citations": [],
            "stripped_citations": [],
            "badge": "Abstained",
            "trace": [*state["trace"], "abstain"],
        }

    def route_after_grade(state: AgentState) -> str:
        if state["action"] == "rewrite" and state["retries"] >= MAX_RETRIES:
            return "abstain"
        return state["action"]

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("calculate", calculate_node)
    builder.add_node("answer", answer_node)
    builder.add_node("abstain", abstain_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "rewrite": "rewrite",
            "calculate": "calculate",
            "answer": "answer",
            "abstain": "abstain",
        },
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("calculate", "answer")
    builder.add_edge("answer", END)
    builder.add_edge("abstain", END)
    return builder.compile()


def run_query(app, question: str) -> dict:
    initial_state: AgentState = {
        "question": question,
        "search_query": question,
        "hits": [],
        "retries": 0,
        "action": "",
        "math_expression": "",
        "calc_result": "",
        "answer": "",
        "valid_citations": [],
        "stripped_citations": [],
        "badge": "",
        "model": "",
        "trace": [],
    }
    return app.invoke(initial_state)


def main() -> None:
    chunks = load_searchable_chunks()
    chunks_by_id = {c["id"]: c for c in chunks}

    # Test Q8 (our failed math question) + Q9 (trap) by default, or pass any question
    queries = (
        [" ".join(sys.argv[1:])]
        if len(sys.argv) > 1
        else [
            "By how many billions of US dollars did total global corporate AI investment increase from 2024 to 2025?",
            "What was Anthropic's annual compute spend in 2025?",
        ]
    )

    with genai.Client() as client:
        ids, vectors = build_or_load_index(chunks, client)
        app = build_graph(client, chunks_by_id, ids, vectors)

        for q in queries:
            result = run_query(app, q)
            print(f"\nQ: {q}")
            print("=" * 72)
            print(f"Badge: [{result['badge']}] | Model: {result['model']}")
            print("Trace:")
            for step in result["trace"]:
                print(f"  -> {step}")
            print(f"\n{result['answer']}\n")
            if result["valid_citations"]:
                print("Referenced sources:")
                for idx in result["valid_citations"]:
                    score, chunk = result["hits"][idx - 1]
                    img = f" | img={Path(chunk['image_path']).name}" if chunk["image_path"] else ""
                    print(
                        f"  [{idx}] {chunk['id']} (p.{chunk['report_page']}, "
                        f"{chunk['chunk_type']}, score={score:.4f}){img}"
                    )


if __name__ == "__main__":
    main()
