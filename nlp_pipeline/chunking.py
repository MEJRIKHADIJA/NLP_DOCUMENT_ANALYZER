# ─────────────────────────────────────
# chunking.py
# Handles all text splitting strategies
# ─────────────────────────────────────

from collections import defaultdict

import spacy
from sklearn.cluster import KMeans
from sentence_transformers import SentenceTransformer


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


def _split_sentences(text):
    nlp = _load_spacy_model("en_core_web_sm", fallback_sentencizer=True)
    doc = nlp(text)
    return [sentence.text.strip() for sentence in doc.sents if sentence.text.strip()]


def sentence_chunking(text):
    return _split_sentences(text)


def semantic_chunking(text, n_clusters):
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [text.strip()] if text.strip() else []

    n_clusters = max(1, min(int(n_clusters), len(sentences)))
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)

    clustering = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = clustering.fit_predict(embeddings)

    grouped_sentences = defaultdict(list)
    for sentence, label in zip(sentences, labels):
        grouped_sentences[int(label)].append(sentence)

    chunks = [" ".join(grouped_sentences[label]).strip() for label in sorted(grouped_sentences)]
    return [chunk for chunk in chunks if chunk]