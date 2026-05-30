# ─────────────────────────────────────
# web.py
# Flask interface for the NLP pipeline
# ─────────────────────────────────────

from flask import Flask, render_template, request

from chunking import sentence_chunking, semantic_chunking
from extraction import extract_entities, render_ner_html
from summarization import extractive_summary, abstractive_summary
from utils import DEFAULT_TEXT


app = Flask(__name__)


def _normalize_text(selected_mode, submitted_text):
    text = (submitted_text or "").strip()
    if selected_mode == "custom" and text:
        return text
    if selected_mode == "sample":
        return text or DEFAULT_TEXT
    return text or DEFAULT_TEXT


def _build_chunks(text, chunk_strategy, cluster_count):
    if chunk_strategy == "semantic":
        try:
            clusters = max(1, int(cluster_count))
        except (TypeError, ValueError):
            clusters = 2
        chunks = semantic_chunking(text, clusters)
        return chunks, "Semantic"

    return sentence_chunking(text), "Sentence"


def _build_summary(text, summary_strategy):
    if summary_strategy == "abstractive":
        return abstractive_summary(text), "Abstractive"

    return extractive_summary(text), "Extractive"


def _build_result_payload(text, chunks=None, chunk_label=None, entities=None, summary=None, summary_label=None):
    payload = {
        "text": text,
        "chunks": chunks,
        "chunk_label": chunk_label,
        "entities": entities,
        "summary": summary,
        "summary_label": summary_label,
        "original_len": len(text),
        "summary_len": len(summary) if summary is not None else None,
        "compression": None,
        "ner_html": render_ner_html(text) if entities is not None else None,
    }
    if summary is not None:
        payload["compression"] = (len(summary) / len(text) * 100) if text else 0
    return payload


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    action = None
    selected_text_mode = "sample"
    submitted_text = DEFAULT_TEXT
    chunk_strategy = "sentence"
    cluster_count = 2
    summary_strategy = "extractive"

    if request.method == "POST":
        action = request.form.get("action", "chunking")
        selected_text_mode = request.form.get("text_mode", "sample")
        submitted_text = request.form.get("text_content", DEFAULT_TEXT)
        chunk_strategy = request.form.get("chunk_strategy", "sentence")
        cluster_count = request.form.get("cluster_count", 2)
        summary_strategy = request.form.get("summary_strategy", "extractive")

        text = _normalize_text(selected_text_mode, submitted_text)
        if action == "chunking":
            chunks, chunk_label = _build_chunks(text, chunk_strategy, cluster_count)
            result = _build_result_payload(text, chunks=chunks, chunk_label=chunk_label)
        elif action == "ner":
            entities = extract_entities(text)
            result = _build_result_payload(text, entities=entities)
        elif action == "summary":
            summary, summary_label = _build_summary(text, summary_strategy)
            result = _build_result_payload(text, summary=summary, summary_label=summary_label)
    else:
        text = DEFAULT_TEXT

    return render_template(
        "index.html",
        default_text=DEFAULT_TEXT,
        selected_text_mode=selected_text_mode,
        submitted_text=submitted_text if submitted_text else DEFAULT_TEXT,
        chunk_strategy=chunk_strategy,
        cluster_count=cluster_count,
        summary_strategy=summary_strategy,
        result=result,
        action=action,
    )


if __name__ == "__main__":
    app.run(debug=True)