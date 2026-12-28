# Evidence-First Research Assistant

An experimental local document research assistant built with Streamlit, PyMuPDF, and Hugging Face extractive models. It extracts page-level text, chunks long documents while preserving page provenance, ranks passages using BM25, and displays source excerpts alongside candidate answers.

## Research questions explored

- Does page-aware chunking preserve enough context for document question answering?
- Does lexical retrieval reduce candidate context before model inference?
- Can the application abstain when the extractive QA model's uncalibrated score is low?
- Can every displayed answer be traced to a concrete page passage?

## Features

- PDF and TXT input.
- Page-aware chunking with configurable overlap.
- BM25 lexical passage ranking.
- Lazy model loading, with GPU use when PyTorch detects CUDA.
- Extractive QA with source page and snippet display.
- Explicit abstention path when retrieval fails or model score is below threshold.
- Unit-tested retrieval/chunking logic and GitHub Actions.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run main.py
```

The first model operation downloads Hugging Face model weights. Internet access may be needed for the initial download; later runs may use the local model cache. GPU support depends on installing a PyTorch build compatible with the local CUDA runtime.

## Tests

Core chunking and retrieval tests do not load transformer models:

```bash
python -m unittest discover -s tests -v
```

## Pipeline

1. Extract text per PDF page or from a TXT file.
2. Split each page into overlapping word windows; retain one-based page numbers and word offsets.
3. Rank chunks for the question using BM25.
4. Run extractive QA over the top retrieved chunks.
5. Display the candidate answer with its source passage, or abstain when the model score is below threshold.

## Limitations and safe use

- The extractive model score is **not calibrated probability** and must not be interpreted as a reliable confidence estimate.
- A high score does not prove that an answer is correct or supported by the source; inspect the displayed passage.
- OCR is not implemented. Scanned/image-only PDFs may return no text.
- BM25 uses lexical overlap and may miss paraphrases or semantically related passages.
- Summarization and QA outputs can hallucinate or omit important context.
- Models execute locally after download, but downloaded weights are third-party artefacts. Review their licences and model cards before commercial use.
- Do not upload confidential client documents to untrusted hosting. The app is designed for local use; do not expose it publicly without authentication and deployment hardening.

## Provenance

An independent improvement of the earlier PDF question-answering prototype in this repository. The new retrieval and evidence pipeline is original code; existing model identifiers are retained as configurable prototype defaults.

## License

No explicit license is declared for the pre-existing repository. Contact the repository owner before reusing the project.
