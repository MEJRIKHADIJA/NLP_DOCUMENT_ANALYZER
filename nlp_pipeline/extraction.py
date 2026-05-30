# ─────────────────────────────────────
# extraction.py
# Handles named entity extraction and display
# ─────────────────────────────────────

import spacy


def _load_spacy_model(model_name, fallback_sentencizer=False):
    try:
        return spacy.load(model_name)
    except OSError:
        if fallback_sentencizer:
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
            return nlp
        raise


def extract_entities(text):
    try:
        nlp = _load_spacy_model("en_core_web_sm")
    except OSError:
        nlp = _load_spacy_model("en_core_web_sm", fallback_sentencizer=True)

    doc = nlp(text)
    entities = {
        "Persons": [],
        "Places": [],
        "Dates": [],
        "Numbers": [],
        "Organizations": [],
        "Events": [],
    }

    label_map = {
        "PERSON": "Persons",
        "GPE": "Places",
        "LOC": "Places",
        "FAC": "Places",
        "DATE": "Dates",
        "TIME": "Dates",
        "CARDINAL": "Numbers",
        "QUANTITY": "Numbers",
        "MONEY": "Numbers",
        "PERCENT": "Numbers",
        "ORG": "Organizations",
        "EVENT": "Events",
    }

    for ent in doc.ents:
        category = label_map.get(ent.label_)
        if category is None:
            continue
        value = ent.text.strip()
        if value and value not in entities[category]:
            entities[category].append(value)

    return entities


def display_entities(entities):
    print("\n════════════════════════════════════════════")
    print("SECTION 2: EXTRACTED FACTS (NER)")
    print("════════════════════════════════════════════")
    print("Category        | Values")
    print("----------------|----------------------------------------")
    for category, values in entities.items():
        rendered = ", ".join(values) if values else "None"
        print(f"{category:<15} | {rendered}")


def render_ner_html(text):
    try:
        nlp = _load_spacy_model("en_core_web_sm", fallback_sentencizer=True)
        doc = nlp(text)
        try:
            from spacy import displacy

            return displacy.render(doc, style="ent", page=False)
        except Exception:
            return ""
    except Exception:
        return ""


def preview_ner_visualization(text):
    try:
        html = render_ner_html(text)
        if html:
            with open("ner_visualization.html", "w", encoding="utf-8") as handle:
                handle.write(html)
            print("NER visualization saved to ner_visualization.html")
        else:
            print("NER visualization could not be rendered in this environment.")
    except Exception:
        print("NER visualization skipped because SpaCy could not load.")