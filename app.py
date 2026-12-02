from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from docling.document_converter import DocumentConverter
from groq import Groq

load_dotenv()

APP_TITLE = "PaperMind AI"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
CHUNK_CHARS = 3_500
MAX_DOCUMENT_CHARS = 160_000

st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1250px;}
      .pm-subtitle {color: #687386; font-size: 1.05rem; margin-top: -0.35rem;}
      .pm-pill {display:inline-block; padding:.24rem .65rem; border-radius:999px;
        background:rgba(92,126,190,.14); font-size:.82rem; margin-right:.35rem;}
      div[data-testid="stMetric"] {background:rgba(120,130,150,.08); padding:12px 16px; border-radius:12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_docling_converter() -> DocumentConverter:
    """Cache Docling's converter so its local pipeline isn't recreated each run."""
    return DocumentConverter()


def split_text(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Split at paragraph boundaries where possible; retain every character."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    chunks: list[str] = []
    current = ""

    def push_piece(piece: str) -> None:
        nonlocal current
        if current:
            chunks.append(current.strip())
            current = ""
        # Very long single paragraphs are split into word-boundary pieces.
        words = piece.split()
        piece_buffer = ""
        for word in words:
            if piece_buffer and len(piece_buffer) + len(word) + 1 > max_chars:
                chunks.append(piece_buffer.strip())
                piece_buffer = word
            else:
                piece_buffer = f"{piece_buffer} {word}".strip()
        current = piece_buffer

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            push_piece(paragraph)
            continue
        candidate = f"{current}\n\n{paragraph}".strip()
        if len(candidate) > max_chars and current:
            chunks.append(current.strip())
            current = paragraph
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks or [text[:max_chars]]


def parse_json_response(content: str) -> dict[str, Any]:
    """Parse JSON object output, allowing for occasional surrounding code fences."""
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
    content = re.sub(r"\s*```$", "", content)
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # Best-effort recovery if a model emits any text around its JSON object.
        start, end = content.find("{"), content.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("The AI response wasn't valid JSON. Please retry with a shorter PDF.")
        data = json.loads(content[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("The AI response had an unexpected format. Please try again.")
    return data


def groq_json(
    client: Groq,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    json_mode: bool = True,
) -> dict[str, Any]:
    request_args: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": max_tokens,
    }
    if json_mode:
        request_args["response_format"] = {"type": "json_object"}
    response = client.chat.completions.create(**request_args)
    content = response.choices[0].message.content
    if not content:
        raise ValueError("Groq returned an empty response. Try again or choose a shorter document.")
    return parse_json_response(content)


def _is_json_generation_error(exc: Exception) -> bool:
    """Detect Groq JSON-validation failures across SDK exception versions."""
    parts = [str(exc)]
    for attr in ("body", "code", "message", "error"):
        value = getattr(exc, attr, None)
        if value is not None:
            try:
                parts.append(json.dumps(value, ensure_ascii=False, default=str))
            except Exception:
                parts.append(str(value))
    message = " ".join(parts).lower()
    return any(token in message for token in (
        "json_validate_failed", "failed to generate json", "json validation",
        "invalid json", "unterminated string", "expecting value",
        "response wasn't valid json", "response was not valid json",
    ))


def _split_chunk_in_half(text: str) -> tuple[str, str]:
    """Split near the middle, preferring a paragraph or word boundary."""
    midpoint = len(text) // 2
    candidates = [text.rfind("\n\n", 0, midpoint), text.rfind(" ", 0, midpoint)]
    cut = max(candidates)
    if cut < len(text) * 0.30:
        cut = text.find(" ", midpoint)
    if cut < 1 or cut > len(text) - 1:
        cut = midpoint
    left, right = text[:cut].strip(), text[cut:].strip()
    if not left or not right:
        left, right = text[:midpoint].strip(), text[midpoint:].strip()
    return left, right


def extract_chunk_notes(
    client: Groq, model: str, chunk: str, index: int | str, total: int, depth: int = 0
) -> dict[str, Any]:
    """Extract small JSON notes; split/retry if the model fails to finish valid JSON."""
    system_prompt = """You are a careful academic reading assistant. Extract accurate, source-grounded notes from a document excerpt. Preserve essential claims, definitions, names, conditions, formulas, numerical results, examples and caveats. The excerpt may begin or end mid-section. Your output must be valid JSON and concise. IMPORTANT JSON RULE: never output a raw backslash character in any string. Write math in plain text (for example, 'S^2 x S^3', 'X(m)_p', 'xi', 'zeta', 'r(p,m)') rather than LaTeX commands. Do not use Markdown fences."""
    user_prompt = f'''Read excerpt {index} of {total}. Return compact notes in this exact JSON shape:
{{
  "chunk_label": "short heading or description",
  "sections": [
    {{
      "heading": "topic or section name",
      "summary": "substantive explanation in 1-3 sentences",
      "key_points": ["specific important point"],
      "key_terms": [{{"term": "term", "definition": "source-grounded definition"}}],
      "evidence": ["important number, result, equation, example, or detail"],
      "caveats": ["limitation, uncertainty, exception, or disagreement"]
    }}
  ],
  "important_names_and_dates": ["source-stated name/date"],
  "tables_or_equations": ["important table/equation detail"]
}}

Strict output limits to ensure the JSON finishes:
- Return 1 or 2 sections maximum.
- Per section: at most 2 key_points, 1 key_term, 1 evidence item, 1 caveat.
- Each summary must be at most 45 words; each list item should be short.
- At most 2 important_names_and_dates and 2 tables_or_equations.
- Use empty arrays when needed. Do not copy long passages.
- Do not output raw backslashes, LaTeX commands, unescaped quotes, or commentary outside the JSON.
- Preserve the meaning of technical notation in plain text; do not invent missing information.

EXCERPT:
{chunk}'''
    try:
        return groq_json(client, model, system_prompt, user_prompt, max_tokens=850)
    except Exception as exc:
        # Smaller inputs and plain-text math reduce both truncation and invalid escapes.
        if _is_json_generation_error(exc) and depth < 5 and len(chunk) > 450:
            left, right = _split_chunk_in_half(chunk)
            if left and right:
                left_notes = extract_chunk_notes(client, model, left, f"{index}a", total, depth + 1)
                right_notes = extract_chunk_notes(client, model, right, f"{index}b", total, depth + 1)
                left_sections = safe_list(left_notes.get("sections"))
                right_sections = safe_list(right_notes.get("sections"))
                return {
                    "chunk_label": safe_text(left_notes.get("chunk_label"), f"Excerpt {index}"),
                    "sections": left_sections + right_sections,
                    "important_names_and_dates": safe_list(left_notes.get("important_names_and_dates")) + safe_list(right_notes.get("important_names_and_dates")),
                    "tables_or_equations": safe_list(left_notes.get("tables_or_equations")) + safe_list(right_notes.get("tables_or_equations")),
                    "fallback": bool(left_notes.get("fallback") or right_notes.get("fallback")),
                }
        if _is_json_generation_error(exc):
            # Last attempt without Groq's server-side JSON validator. This lets
            # local parsing handle occasional model quirks instead of aborting.
            try:
                return groq_json(client, model, system_prompt, user_prompt, max_tokens=650, json_mode=False)
            except Exception:
                # Fail soft: retain a clearly-labelled excerpt preview and continue
                # building the study guide rather than crashing the whole PDF run.
                excerpt_preview = re.sub(r"\s+", " ", chunk).strip()[:650]
                if len(re.sub(r"\s+", " ", chunk).strip()) > 650:
                    excerpt_preview += " …"
                return {
                    "chunk_label": f"Excerpt {index} (source preview fallback)",
                    "sections": [{
                        "heading": f"Excerpt {index} — AI extraction needs review",
                        "summary": excerpt_preview,
                        "key_points": [],
                        "key_terms": [],
                        "evidence": [],
                        "caveats": ["AI note extraction failed for this excerpt. The preview above is source text, not an AI summary; consult the Source text tab for the full excerpt."],
                    }],
                    "important_names_and_dates": [],
                    "tables_or_equations": [],
                    "fallback": True,
                }
        raise


def _make_compact_outline(chunk_notes: list[dict[str, Any]], max_chars: int = 4200) -> tuple[list[dict[str, Any]], bool]:
    """Build a small outline for global visual selection without duplicating all note detail."""
    rows: list[dict[str, Any]] = []
    for note in chunk_notes:
        chunk_label = safe_text(note.get("chunk_label"), "Document excerpt")
        sections = safe_list(note.get("sections"))
        for sec in sections:
            if not isinstance(sec, dict):
                continue
            row: dict[str, Any] = {
                "chunk": chunk_label[:90],
                "heading": safe_text(sec.get("heading"), "Topic")[:120],
                "summary": safe_text(sec.get("summary"))[:170],
            }
            points = safe_list(sec.get("key_points"))
            terms = safe_list(sec.get("key_terms"))
            evidence = safe_list(sec.get("evidence"))
            if points:
                row["point"] = str(points[0])[:150]
            if terms and isinstance(terms[0], dict):
                row["term"] = safe_text(terms[0].get("term"))[:70]
            if evidence:
                row["evidence"] = str(evidence[0])[:110]
            rows.append(row)

    full = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    if len(full) <= max_chars:
        return rows, False
    if not rows:
        return [], True

    # Keep headings from across the document rather than only its first pages.
    step = max(1, math.ceil(len(rows) / 24))
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()
    for row in rows[::step]:
        trial = selected + [row]
        if len(json.dumps(trial, ensure_ascii=False, separators=(",", ":"))) <= max_chars:
            selected.append(row)
            selected_ids.add(id(row))
    for row in rows:
        if id(row) in selected_ids:
            continue
        trial = selected + [row]
        if len(json.dumps(trial, ensure_ascii=False, separators=(",", ":"))) <= max_chars:
            selected.append(row)
            selected_ids.add(id(row))
    return selected, True


def build_adaptive_guide(client: Groq, model: str, chunk_notes: list[dict[str, Any]], original_title: str) -> dict[str, Any]:
    """Use compact context for global design and retain all chunk-level notes locally."""
    system_prompt = """You are PaperMind, an adaptive learning designer. Classify the document and choose presentation components based on its actual subject and knowledge structure. Mathematics may need equation steps; history may need timelines/cause-effect; biology may need process/cycle diagrams; philosophy or religion may need concept/argument maps and contextual passages; empirical science may need methods/results/evidence; business may need comparisons and metrics. Mixed-field documents may combine styles. Be faithful: never invent facts, quotes, citations, dates or numbers. Return exactly one valid JSON object, with compact content and complete JSON. Never output raw backslash characters or LaTeX commands; write mathematical notation in plain text. Keep strings short. Allowed visual kinds: concept_map, timeline, process_flow, comparison, argument_map, equation_steps, cycle, table."""

    outline, outline_was_condensed = _make_compact_outline(chunk_notes)
    outline_json = json.dumps(outline, ensure_ascii=False, separators=(",", ":"))
    user_prompt = f'''Create the global design for an adaptive study guide from this outline extracted from a PDF.
Document filename/title hint: {original_title[:180]}

Return exactly this JSON shape:
{{
  "title": "document title",
  "field": "best-fit field or mixed field",
  "confidence": "High, Medium, or Low",
  "document_type": "e.g. research paper, lecture chapter, historical source",
  "presentation_rationale": "why the selected formats fit this content",
  "overview": "useful overview grounded in the outline",
  "key_takeaways": ["important takeaway"],
  "visuals": [
    {{"kind": "one allowed visual kind", "title": "visual title", "description": "what it communicates", "items": [{{"label": "node/event/step", "detail": "short grounded explanation", "date": "date if stated, otherwise empty", "group": "optional category"}}], "connections": [{{"from": "exact item label", "to": "exact item label", "label": "supported relationship"}}], "columns": ["column heading"], "rows": [["cell value"]]}}
  ],
  "review_cards": [{{"question": "study question", "answer": "grounded answer", "category": "concept, method, evidence, date, formula, etc."}}],
  "coverage_notes": ["qualification or reminder to consult source"]
}}

Rules:
- Choose 1-3 genuinely useful visuals; do not force timelines or equations where they don't fit.
- Each visual can have at most 6 items and each item detail should be concise.
- Generate at most 6 review cards and 5 key takeaways.
- Do not invent dates; use an empty date if no date appears in the outline.
- Use only supported relationships between items. Tables/comparisons need columns and rows when appropriate.
- This is a compact outline, not the full source. Make no claims beyond it, and note that exact details should be checked in the source.
- Keep the response concise and finish valid JSON without Markdown fences.

COMPACT OUTLINE:
{outline_json}'''

    # Keep prompt + completion comfortably below a limited TPM budget.
    try:
        guide = groq_json(client, model, system_prompt, user_prompt, max_tokens=1200)
    except Exception as exc:
        if _is_json_generation_error(exc):
            # Retry with much less context and fewer output tokens.
            shorter_outline = outline[:6]
            retry_prompt = user_prompt.replace(outline_json, json.dumps(shorter_outline, ensure_ascii=False, separators=(",", ":")))
            try:
                guide = groq_json(client, model, system_prompt, retry_prompt, max_tokens=850)
            except Exception as retry_exc:
                if not _is_json_generation_error(retry_exc):
                    raise
                # Keep the detailed section notes usable even if layout JSON fails.
                joined = " ".join(
                    safe_text(sec.get("heading")) + " " + safe_text(sec.get("summary"))
                    for note in chunk_notes for sec in safe_list(note.get("sections")) if isinstance(sec, dict)
                ).lower()
                if any(w in joined for w in ("theorem", "equation", "lemma", "proof", "rotation number", "formula")):
                    inferred_field, visual_kind = "Mathematics / technical research", "equation_steps"
                elif any(w in joined for w in ("century", "historical", "war", "revolution", "dynasty", "timeline")):
                    inferred_field, visual_kind = "History", "timeline"
                elif any(w in joined for w in ("cell", "organism", "protein", "dna", "biological")):
                    inferred_field, visual_kind = "Biology / life sciences", "process_flow"
                elif any(w in joined for w in ("philosophy", "ethical", "religious", "theology", "interpretation", "argument")):
                    inferred_field, visual_kind = "Philosophy / humanities", "argument_map"
                else:
                    inferred_field, visual_kind = "Interdisciplinary / research", "concept_map"
                first_sections = [sec for note in chunk_notes for sec in safe_list(note.get("sections")) if isinstance(sec, dict)]
                fallback_items = []
                for sec in first_sections[:6]:
                    label = safe_text(sec.get("heading"), "Topic")[:80]
                    detail = safe_text(sec.get("summary"))[:140]
                    fallback_items.append({"label": label, "detail": detail})
                guide = {
                    "title": Path(original_title).stem or "PaperMind Study Guide",
                    "field": inferred_field,
                    "confidence": "Medium",
                    "document_type": "Document study guide",
                    "presentation_rationale": "A local fallback selected the visual format because Groq could not validate the layout JSON. Detailed notes below come from the extracted document excerpts.",
                    "overview": "This guide organizes the source into section-level notes. Use the extracted headings, evidence, definitions, and caveats below as the main study material, and verify technical details against the PDF.",
                    "key_takeaways": [safe_text(sec.get("summary")) for sec in first_sections[:4] if safe_text(sec.get("summary"))],
                    "visuals": [{"kind": visual_kind, "title": "Main topics in this document", "description": "A lightweight map of extracted topics. Connections are not inferred unless supported by the notes.", "items": fallback_items, "connections": [], "columns": [], "rows": []}] if fallback_items else [],
                    "review_cards": [],
                    "coverage_notes": ["Groq could not complete the adaptive layout JSON, so a fallback layout was used. The section notes were retained. Verify formulas, numerical results, and references against the original PDF."],
                }
        else:
            raise

    # Restore detailed notes extracted chunk-by-chunk. They are not sent back to
    # Groq wholesale, avoiding a second giant request that would exceed TPM limits.
    detailed_sections: list[dict[str, Any]] = []
    for note in chunk_notes:
        chunk_label = safe_text(note.get("chunk_label"), "Document excerpt")
        for sec in safe_list(note.get("sections")):
            if not isinstance(sec, dict):
                continue
            detailed_sections.append({
                "heading": safe_text(sec.get("heading"), chunk_label),
                "summary": safe_text(sec.get("summary")),
                "key_points": safe_list(sec.get("key_points")),
                "key_terms": safe_list(sec.get("key_terms")),
                "evidence": safe_list(sec.get("evidence")),
                "caveats": safe_list(sec.get("caveats")),
                "source_context": chunk_label,
            })
    guide["sections"] = detailed_sections
    if any(bool(note.get("fallback")) for note in chunk_notes):
        guide["coverage_notes"] = safe_list(guide.get("coverage_notes")) + [
            "At least one excerpt could not be converted into structured AI notes after retries. A source-text preview is shown for that excerpt; it is not an AI-generated summary. Check the Source text tab for the full passage."
        ]
    if outline_was_condensed:
        guide["coverage_notes"] = safe_list(guide.get("coverage_notes")) + [
            "The AI used a condensed outline sampled across the document to choose the global visuals. Detailed extracted section notes are shown separately; verify critical information against the original PDF."
        ]
    return guide


def safe_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def safe_text(value: Any, fallback: str = "") -> str:
    return value.strip() if isinstance(value, str) and value.strip() else fallback


def esc_dot(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render_graph(visual: dict[str, Any]) -> None:
    items = safe_list(visual.get("items"))
    connections = safe_list(visual.get("connections"))
    if not items:
        st.info("The AI selected this visual format but didn't return enough nodes to draw it. See its description and the related notes below.")
        return
    labels = [safe_text(item.get("label"), f"Idea {i + 1}") if isinstance(item, dict) else str(item) for i, item in enumerate(items)]
    details = [safe_text(item.get("detail")) if isinstance(item, dict) else "" for item in items]
    lines = ["digraph PaperMind {", 'graph [rankdir="LR", bgcolor="transparent", pad="0.25", nodesep="0.45", ranksep="0.6"];', 'node [shape="box", style="rounded,filled", fillcolor="#E8F0FE", color="#9BB8E8", fontname="Arial", fontsize="11", margin="0.16,0.10"];', 'edge [color="#8190A5", fontname="Arial", fontsize="9", arrowsize="0.7"];']
    node_ids: dict[str, str] = {}
    for i, label in enumerate(labels):
        node_id = f"n{i}"
        node_ids[label] = node_id
        label_with_detail = label if not details[i] else f"{label} — {details[i][:150]}"
        lines.append(f'{node_id} [label="{esc_dot(label_with_detail)}"];')
    for edge in connections:
        if not isinstance(edge, dict):
            continue
        src = safe_text(edge.get("from"))
        dst = safe_text(edge.get("to"))
        if src not in node_ids or dst not in node_ids:
            continue
        edge_label = safe_text(edge.get("label"))
        suffix = f' [label="{esc_dot(edge_label)}"]' if edge_label else ""
        lines.append(f"{node_ids[src]} -> {node_ids[dst]}{suffix};")
    if not connections and len(labels) > 1:
        for i in range(len(labels) - 1):
            lines.append(f"n{i} -> n{i + 1};")
    lines.append("}")
    st.graphviz_chart("\n".join(lines), use_container_width=True)
    with st.expander("View concepts and relationships"):
        for i, label in enumerate(labels):
            st.markdown(f"**{i + 1}. {label}**" + (f" — {details[i]}" if details[i] else ""))
        if connections:
            st.caption("Relationships")
            for edge in connections:
                if isinstance(edge, dict):
                    relation = f"{safe_text(edge.get('from'))} → {safe_text(edge.get('to'))}"
                    if safe_text(edge.get("label")):
                        relation += f" ({safe_text(edge.get('label'))})"
                    st.write(f"- {relation}")


def render_visual(visual: dict[str, Any], idx: int) -> None:
    kind = safe_text(visual.get("kind"), "concept_map").lower()
    st.subheader(f"{idx}. {safe_text(visual.get('title'), kind.replace('_', ' ').title())}")
    desc = safe_text(visual.get("description"))
    if desc:
        st.write(desc)

    if kind in {"timeline"}:
        items = safe_list(visual.get("items"))
        if not items:
            render_graph(visual)
            return
        for item in items:
            if isinstance(item, dict):
                date = safe_text(item.get("date"), "Date not specified")
                st.markdown(f"**{date} · {safe_text(item.get('label'), 'Event')}**")
                detail = safe_text(item.get("detail"))
                if detail:
                    st.write(detail)
                st.divider()
            else:
                st.write(f"- {item}")
        return

    if kind in {"table", "comparison"}:
        rows = safe_list(visual.get("rows"))
        columns = safe_list(visual.get("columns"))
        if rows and columns:
            normalized_rows = []
            for row in rows:
                if isinstance(row, list):
                    normalized_rows.append(row[: len(columns)] + [""] * max(0, len(columns) - len(row)))
            if normalized_rows:
                st.dataframe([dict(zip(columns, row)) for row in normalized_rows], use_container_width=True, hide_index=True)
        else:
            render_graph(visual)
        return

    render_graph(visual)
    if kind == "equation_steps":
        st.caption("Check formulas, symbols, and assumptions against the original source before relying on them.")


def to_markdown(guide: dict[str, Any]) -> str:
    parts = [f"# {safe_text(guide.get('title'), 'PaperMind Study Guide')}", "", f"**Field:** {safe_text(guide.get('field'), 'Not classified')}  ", f"**Document type:** {safe_text(guide.get('document_type'), 'Not classified')}", "", "## Overview", safe_text(guide.get("overview")), "", "## Key takeaways"]
    for item in safe_list(guide.get("key_takeaways")):
        parts.append(f"- {item}")
    parts += ["", "## Section-by-section notes"]
    for sec in safe_list(guide.get("sections")):
        if not isinstance(sec, dict):
            continue
        parts += ["", f"### {safe_text(sec.get('heading'), 'Section')}", safe_text(sec.get("summary"))]
        for point in safe_list(sec.get("key_points")):
            parts.append(f"- {point}")
        terms = safe_list(sec.get("key_terms"))
        if terms:
            parts.append("**Key terms**")
            for term in terms:
                if isinstance(term, dict):
                    parts.append(f"- **{safe_text(term.get('term'))}:** {safe_text(term.get('definition'))}")
        for evidence in safe_list(sec.get("evidence")):
            parts.append(f"- **Evidence/detail:** {evidence}")
        for caveat in safe_list(sec.get("caveats")):
            parts.append(f"- **Caveat:** {caveat}")
        context = safe_text(sec.get("source_context"))
        if context:
            parts.append(f"*Source context: {context}* ")
    parts += ["", "## Review cards"]
    for card in safe_list(guide.get("review_cards")):
        if isinstance(card, dict):
            parts += [f"**Q: {safe_text(card.get('question'))}**", f"A: {safe_text(card.get('answer'))}", ""]
    parts += ["", "## Coverage notes"]
    for item in safe_list(guide.get("coverage_notes")):
        parts.append(f"- {item}")
    return "\n".join(parts).strip() + "\n"


def run_pipeline(pdf_bytes: bytes, filename: str, api_key: str, model: str) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    with tempfile.TemporaryDirectory(prefix="papermind_") as temp_dir:
        safe_name = Path(filename).name or "uploaded.pdf"
        input_path = Path(temp_dir) / safe_name
        input_path.write_bytes(pdf_bytes)
        converter = get_docling_converter()
        result = converter.convert(str(input_path))
        markdown = result.document.export_to_markdown()

    if not markdown or not markdown.strip():
        raise ValueError("Docling couldn't extract readable text from this PDF. If it is scanned, try a text-based PDF or enable/configure OCR in a later version.")

    source_text = markdown.strip()
    truncation_note = None
    if len(source_text) > MAX_DOCUMENT_CHARS:
        source_text = source_text[:MAX_DOCUMENT_CHARS]
        truncation_note = f"The extracted document exceeded the MVP processing limit of {MAX_DOCUMENT_CHARS:,} characters. The beginning was analyzed; later content may be missing. Use a shorter PDF for complete coverage."

    chunks = split_text(source_text)
    client = Groq(api_key=api_key)
    notes: list[dict[str, Any]] = []
    progress = st.progress(0, text="Preparing document…")
    status = st.empty()
    total_steps = len(chunks) + 1

    for i, chunk in enumerate(chunks, start=1):
        status.info(f"Reading document chunk {i}/{len(chunks)} with Groq…")
        notes.append(extract_chunk_notes(client, model, chunk, i, len(chunks)))
        progress.progress(i / total_steps, text=f"Extracting key information ({i}/{len(chunks)})")

    status.info("Choosing the best presentation style and building the study guide…")
    guide = build_adaptive_guide(client, model, notes, filename)
    if truncation_note:
        guide["coverage_notes"] = safe_list(guide.get("coverage_notes")) + [truncation_note]
    progress.progress(1.0, text="Study guide ready")
    status.empty()
    return guide, markdown, notes


def render_guide(guide: dict[str, Any], original_markdown: str) -> None:
    title = safe_text(guide.get("title"), "Your adaptive study guide")
    st.title(title)
    st.markdown(
        f'<span class="pm-pill">{safe_text(guide.get("field"), "Field not classified")}</span>'
        f'<span class="pm-pill">{safe_text(guide.get("document_type"), "Document type unknown")}</span>'
        f'<span class="pm-pill">Confidence: {safe_text(guide.get("confidence"), "Unspecified")}</span>',
        unsafe_allow_html=True,
    )
    rationale = safe_text(guide.get("presentation_rationale"))
    if rationale:
        st.caption(rationale)

    overview_tab, visuals_tab, notes_tab, cards_tab, source_tab = st.tabs(
        ["✨ Overview", "🗺️ Adaptive visuals", "📚 Detailed notes", "🧠 Revision cards", "📄 Source text"]
    )
    with overview_tab:
        st.subheader("The big picture")
        st.write(safe_text(guide.get("overview"), "No overview was generated."))
        takeaways = safe_list(guide.get("key_takeaways"))
        if takeaways:
            st.subheader("Key takeaways")
            for point in takeaways:
                st.markdown(f"- {point}")
        sections = safe_list(guide.get("sections"))
        cards = safe_list(guide.get("review_cards"))
        a, b, c = st.columns(3)
        a.metric("Sections / topics", len(sections))
        b.metric("Visuals selected", len(safe_list(guide.get("visuals"))))
        c.metric("Revision cards", len(cards))
        coverage = safe_list(guide.get("coverage_notes"))
        if coverage:
            st.subheader("Coverage & cautions")
            for item in coverage:
                st.warning(str(item))
        st.download_button(
            "⬇️ Download study guide (Markdown)",
            data=to_markdown(guide),
            file_name="papermind_study_guide.md",
            mime="text/markdown",
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Download structured guide (JSON)",
            data=json.dumps(guide, ensure_ascii=False, indent=2),
            file_name="papermind_study_guide.json",
            mime="application/json",
            use_container_width=True,
        )

    with visuals_tab:
        visuals = safe_list(guide.get("visuals"))
        if not visuals:
            st.info("The model didn't select a visual for this document. The section notes are still available.")
        for i, visual in enumerate(visuals, start=1):
            if isinstance(visual, dict):
                render_visual(visual, i)
                st.divider()

    with notes_tab:
        sections = safe_list(guide.get("sections"))
        if not sections:
            st.info("No section notes were returned.")
        for i, sec in enumerate(sections, start=1):
            if not isinstance(sec, dict):
                continue
            heading = safe_text(sec.get("heading"), f"Topic {i}")
            with st.expander(f"{i}. {heading}", expanded=(i == 1)):
                st.write(safe_text(sec.get("summary"), "No mini-paragraph provided."))
                points = safe_list(sec.get("key_points"))
                if points:
                    st.markdown("**Important details**")
                    for point in points:
                        st.markdown(f"- {point}")
                terms = safe_list(sec.get("key_terms"))
                if terms:
                    st.markdown("**Key terms**")
                    for term in terms:
                        if isinstance(term, dict):
                            st.markdown(f"- **{safe_text(term.get('term'))}:** {safe_text(term.get('definition'))}")
                evidence = safe_list(sec.get("evidence"))
                if evidence:
                    st.markdown("**Evidence, examples, and specifics**")
                    for item in evidence:
                        st.markdown(f"- {item}")
                caveats = safe_list(sec.get("caveats"))
                if caveats:
                    st.markdown("**Caveats and limitations**")
                    for item in caveats:
                        st.markdown(f"- {item}")
                context = safe_text(sec.get("source_context"))
                if context:
                    st.caption(f"Source context: {context}")

    with cards_tab:
        cards = safe_list(guide.get("review_cards"))
        if not cards:
            st.info("No revision cards were generated.")
        for i, card in enumerate(cards, start=1):
            if isinstance(card, dict):
                with st.container(border=True):
                    category = safe_text(card.get("category"), "Review")
                    st.caption(f"CARD {i} · {category}")
                    st.markdown(f"**{safe_text(card.get('question'), 'Question')}**")
                    with st.expander("Reveal answer"):
                        st.write(safe_text(card.get("answer"), "No answer provided."))

    with source_tab:
        st.caption("Text extracted by Docling. Verify critical details against the original PDF. Page-level citations are not included in this MVP.")
        st.download_button(
            "Download extracted Markdown",
            data=original_markdown,
            file_name="extracted_document.md",
            mime="text/markdown",
        )
        st.markdown(original_markdown[:50_000])
        if len(original_markdown) > 50_000:
            st.info("Only the first 50,000 characters are previewed here; the downloaded Markdown contains the full extracted text.")


def main() -> None:
    with st.sidebar:
        st.header("⚙️ Settings")
        api_key = st.text_input(
            "Groq API key",
            value=os.getenv("GROQ_API_KEY", ""),
            type="password",
            help="Get a key from the Groq Console. The key is used for this session and isn't written to the project files.",
        )
        model = st.text_input("Groq model ID", value=DEFAULT_MODEL, help="Default: openai/gpt-oss-20b")
        st.caption("Docling extracts the PDF locally. Extracted text is sent to Groq for AI analysis.")
        st.caption("For private or sensitive documents, check your organization's data-handling rules before using an external API.")

    st.title("🧠 PaperMind AI")
    st.markdown('<p class="pm-subtitle">Upload a document. Let AI choose how its knowledge should be explained.</p>', unsafe_allow_html=True)
    st.write("PaperMind detects the subject and selects suitable learning components—such as timelines, concept maps, process flows, comparison tables, or equation steps—then builds detailed notes and revision cards.")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"], help="For the first demo, use a text-based PDF of a manageable length (for example, a 5–25 page document).")
    if uploaded:
        st.info(f"Selected: **{uploaded.name}** · {uploaded.size / 1024:.0f} KB")
        if uploaded.size > 25 * 1024 * 1024:
            st.warning("This prototype is intended for PDFs up to about 25 MB. Larger files may run out of memory or take a long time.")
        if st.button("✨ Create adaptive study guide", type="primary", use_container_width=True):
            if not api_key.strip():
                st.error("Enter your Groq API key in the sidebar first.")
                st.stop()
            if not model.strip():
                st.error("Enter a Groq model ID in the sidebar.")
                st.stop()
            try:
                with st.spinner("Docling is parsing the PDF on your computer. First run may download local models…"):
                    guide, original_markdown, _ = run_pipeline(
                        uploaded.getvalue(), uploaded.name, api_key.strip(), model.strip()
                    )
                st.session_state["papermind_guide"] = guide
                st.session_state["papermind_source"] = original_markdown
                st.session_state["papermind_filename"] = uploaded.name
                st.success("Your adaptive study guide is ready.")
            except Exception as exc:
                st.error(f"Could not build the guide: {exc}")
                with st.expander("Troubleshooting"):
                    st.markdown(
                        "- Confirm the Groq API key is valid and the selected model is available to your account.\n"
                        "- Check your internet connection for the first Docling run and Groq calls.\n"
                        "- Try a shorter, text-based PDF.\n"
                        "- If Docling fails on Windows, try Python 3.11 in a fresh virtual environment.\n"
                        "- If Groq rejects generated JSON, this version retries the affected excerpt by splitting it into smaller pieces. If it still fails, rerun once or try a smaller PDF.\n"
                        "- If you see a Groq 413/TPM error, the app reduces the final synthesis context; retry after the rate window resets if you've already made many requests."
                    )
    if "papermind_guide" in st.session_state:
        st.divider()
        render_guide(st.session_state["papermind_guide"], st.session_state.get("papermind_source", ""))
    else:
        st.markdown("### What makes it adaptive?")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**🔎 Understand**")
            st.caption("Docling extracts reading order, text, tables, and document structure locally.")
        with c2:
            st.markdown("**🧭 Choose**")
            st.caption("Groq identifies the field and chooses visual formats that fit the knowledge.")
        with c3:
            st.markdown("**🧩 Teach**")
            st.caption("PaperMind creates section notes, a visual overview, and revision cards.")


if __name__ == "__main__":
    main()
