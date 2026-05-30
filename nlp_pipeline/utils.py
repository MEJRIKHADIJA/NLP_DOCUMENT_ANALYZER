# ─────────────────────────────────────
# utils.py
# Handles shared helpers and output formatting
# ─────────────────────────────────────

import json


DEFAULT_TEXT = (
    "The Eiffel Tower, located in Paris, France, was constructed "
    "between 1887 and 1889 as the entrance arch to the 1889 World's "
    "Fair. It was designed by Gustave Eiffel's engineering company "
    "and initially faced criticism from artists and intellectuals "
    "who considered it an eyesore. Today, the Eiffel Tower is one "
    "of the most visited monuments in the world, attracting over 7 "
    "million visitors annually. In 2015, special lighting systems "
    "were added to enhance its nighttime appearance and improve "
    "energy efficiency."
)


def get_input_text():
    print("Choose an input source:")
    print("[1] Use the built-in sample text")
    print("[2] Enter custom text")
    choice = input("Select an option [1]: ").strip() or "1"

    if choice == "2":
        print("Enter/paste your text. Finish with an empty line:")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        custom_text = "\n".join(lines).strip()
        return custom_text or DEFAULT_TEXT

    return DEFAULT_TEXT


def display_chunks(chunks, method):
    print("\n════════════════════════════════")
    print("SECTION 1: CHUNKS")
    print("════════════════════════════════")
    print(f"[Method used: {method}]")
    for index, chunk in enumerate(chunks, start=1):
        print(f"Chunk {index}: {chunk}")
    print(f"Total chunks: {len(chunks)}")


def display_summary(summary, method, original_len):
    summary_len = len(summary)
    compression = (summary_len / original_len * 100) if original_len else 0

    print("\n════════════════════════════════════════════")
    print("SECTION 3: SUMMARY")
    print("════════════════════════════════════════════")
    print(f"[Method used: {method}]")
    print(f"Original length : {original_len} characters")
    print(f"Summary         : \"{summary}\"")
    print(f"Summary length  : {summary_len} characters")
    print(f"Compression     : {compression:.2f}%")


def prompt_chunking_strategy():
    print("\n┌─────────────────────────────────────┐")
    print("│   Choose a Chunking Strategy:       │")
    print("│   [1] Sentence Splitting (SpaCy)    │")
    print("│   [2] Semantic Chunking (KMeans)    │")
    print("└─────────────────────────────────────┘")
    chunk_choice = input("Select a chunking strategy [1]: ").strip() or "1"

    if chunk_choice == "2":
        cluster_input = input("How many semantic clusters? (e.g., 2): ").strip() or "2"
        try:
            cluster_count = max(1, int(cluster_input))
        except ValueError:
            cluster_count = 2
        return "Semantic", cluster_count

    return "Sentence", None


def prompt_summarization_method():
    print("\n┌──────────────────────────────────────────┐")
    print("│   Choose a Summarization Method:         │")
    print("│   [1] Extractive Summarization (TextRank)│")
    print("│   [2] Abstractive Summarization (PEGASUS)│")
    print("└──────────────────────────────────────────┘")
    summary_choice = input("Select a summarization method [1]: ").strip() or "1"

    if summary_choice == "2":
        return "Abstractive"

    return "Extractive"


def prompt_ner_visualization():
    return input("Render SpaCy NER visualization to HTML? [y/N]: ").strip().lower()


def prompt_export_results():
    return input("Export results to results.json and results.txt? [y/N]: ").strip().lower()


def export_results(text, chunks, entities, summary, chunk_method, summary_method):
    payload = {
        "text": text,
        "chunk_method": chunk_method,
        "chunks": chunks,
        "entities": entities,
        "summary_method": summary_method,
        "summary": summary,
    }
    with open("results.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    with open("results.txt", "w", encoding="utf-8") as handle:
        handle.write("SECTION 1: CHUNKS\n")
        handle.write(f"Method used: {chunk_method}\n")
        for index, chunk in enumerate(chunks, start=1):
            handle.write(f"Chunk {index}: {chunk}\n")
        handle.write("\nSECTION 2: EXTRACTED FACTS (NER)\n")
        for category, values in entities.items():
            rendered = ", ".join(values) if values else "None"
            handle.write(f"{category}: {rendered}\n")
        handle.write("\nSECTION 3: SUMMARY\n")
        handle.write(f"Method used: {summary_method}\n")
        handle.write(f"Summary: {summary}\n")