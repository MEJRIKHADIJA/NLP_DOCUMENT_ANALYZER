# NLP Document Analyzer

## Project Structure

```text
nlp_pipeline/
├── main.py
├── chunking.py
├── extraction.py
├── summarization.py
├── utils.py
├── web.py
├── templates/
│   └── index.html
└── static/
	└── style.css
```

## Install Dependencies

```bash
pip install spacy pytextrank sentence-transformers transformers torch scikit-learn
pip install flask
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
```

## Run CLI

From inside the `nlp_pipeline` folder:

```bash
python main.py
```

## Run Flask UI

From inside the `nlp_pipeline` folder:

```bash
python web.py
```

Then open the local address shown in the terminal, usually `http://127.0.0.1:5000`.

In the web UI, use the separate buttons to run only one task at a time:

- Run Chunking
- Run NER
- Run Summary

## Notes

- Sentence chunking uses SpaCy sentence boundaries.
- Semantic chunking uses `sentence-transformers` and `KMeans`.
- Extractive summarization uses SpaCy plus `pytextrank`.
- Abstractive summarization uses `google/pegasus-xsum` from HuggingFace Transformers.
- The app can export `results.json` and `results.txt` when requested.# NLP_DOCUMENT_ANALYZER
