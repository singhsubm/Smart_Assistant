"""Lazy-loaded local summarization and evidence-first extractive QA."""

from __future__ import annotations

from functools import lru_cache

from document_pipeline import chunk_pages, rank_chunks


@lru_cache(maxsize=1)
def _load_models():
    """Load Hugging Face pipelines only when the first model operation is requested."""
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    summarizer = pipeline(
        "summarization", model="Falconsai/text_summarization", device=device
    )
    qa_model = pipeline(
        "question-answering", model="deepset/roberta-base-squad2", device=device
    )
    return summarizer, qa_model


def summarize_pages(pages: list[tuple[int, str]], *, max_words: int = 220) -> str:
    """Summarize every extracted page in bounded chunks; skip empty documents."""
    chunks = chunk_pages(pages, max_words=max_words, overlap_words=25)
    if not chunks:
        return "No extractable text was found in this document."

    summarizer, _ = _load_models()
    summaries = []
    for chunk in chunks:
        result = summarizer(
            chunk.text,
            max_length=120,
            min_length=20,
            do_sample=False,
            truncation=True,
        )
        if result and result[0].get("summary_text", "").strip():
            summaries.append(
                f"[Page {chunk.page_number}] {result[0]['summary_text'].strip()}"
            )
    return "\n\n".join(summaries) or "The summarizer returned no text."


def answer_question(
    pages: list[tuple[int, str]],
    question: str,
    *,
    top_k: int = 5,
    min_model_score: float = 0.35,
) -> dict:
    """Answer from retrieved chunks and return the source snippets used."""
    if not question.strip():
        raise ValueError("Please enter a question")

    chunks = chunk_pages(pages)
    ranked = rank_chunks(question, chunks, top_k=top_k)
    if not ranked:
        return {
            "answer": "I could not find relevant text in the document.",
            "model_score": None,
            "sources": [],
            "abstained": True,
        }

    _, qa_model = _load_models()
    candidates = []
    for chunk, retrieval_score in ranked:
        result = qa_model(question=question, context=chunk.text)
        answer = (result.get("answer") or "").strip()
        model_score = float(result.get("score", 0.0))
        if answer and answer.lower() not in {"unknown", "none"}:
            candidates.append((model_score, retrieval_score, answer, chunk))

    if not candidates:
        return {
            "answer": "I could not extract a supported answer from the retrieved passages.",
            "model_score": None,
            "sources": [
                {"page": chunk.page_number, "snippet": chunk.text}
                for chunk, _ in ranked
            ],
            "abstained": True,
        }

    model_score, _, answer, best_chunk = max(
        candidates, key=lambda item: (item[0], item[1])
    )
    abstained = model_score < min_model_score
    return {
        "answer": (
            "The retrieved evidence was not strong enough to answer confidently."
            if abstained else answer
        ),
        "model_score": round(model_score, 6),
        "sources": [{
            "page": best_chunk.page_number,
            "snippet": best_chunk.text,
            "chunk_id": best_chunk.chunk_id,
        }],
        "abstained": abstained,
    }
