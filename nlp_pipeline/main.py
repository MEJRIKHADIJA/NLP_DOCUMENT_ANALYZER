# ─────────────────────────────────────
# main.py
# Handles menus and pipeline control
# ─────────────────────────────────────

from chunking import sentence_chunking, semantic_chunking
from extraction import extract_entities, display_entities, preview_ner_visualization
from summarization import extractive_summary, abstractive_summary
from utils import (
    get_input_text,
    display_chunks,
    display_summary,
    export_results,
    prompt_chunking_strategy,
    prompt_summarization_method,
    prompt_ner_visualization,
    prompt_export_results,
)


def main():
    text = get_input_text()

    chunk_method, chunk_arg = prompt_chunking_strategy()
    chunks = sentence_chunking(text) if chunk_method == "Sentence" else semantic_chunking(text, chunk_arg)
    display_chunks(chunks, chunk_method)

    entities = extract_entities(text)
    display_entities(entities)

    if prompt_ner_visualization() == "y":
        preview_ner_visualization(text)

    summary_method = prompt_summarization_method()
    summary = extractive_summary(text) if summary_method == "Extractive" else abstractive_summary(text)
    display_summary(summary, summary_method, len(text))

    if prompt_export_results() == "y":
        export_results(text, chunks, entities, summary, chunk_method, summary_method)
        print("Results exported to results.json and results.txt")


if __name__ == "__main__":
    main()