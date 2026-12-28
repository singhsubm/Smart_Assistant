"""Evidence-preserving chunking and lightweight lexical retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    page_number: int
    text: str
    start_word: int
    end_word: int


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def chunk_pages(
    pages: Iterable[tuple[int, str]],
    *,
    max_words: int = 180,
    overlap_words: int = 35,
) -> list[TextChunk]:
    """Split page text into overlapping chunks without losing page provenance."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be between 0 and max_words - 1")

    chunks: list[TextChunk] = []
    for page_number, text in pages:
        if page_number < 1:
            raise ValueError("page numbers must be one-based positive integers")
        words = text.split()
        if not words:
            continue
        step = max_words - overlap_words
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunk_text = " ".join(words[start:end]).strip()
            if chunk_text:
                chunks.append(TextChunk(
                    chunk_id=f"p{page_number}-w{start}-{end}",
                    page_number=page_number,
                    text=chunk_text,
                    start_word=start,
                    end_word=end,
                ))
            if end == len(words):
                break
            start += step
    return chunks


def rank_chunks(
    question: str,
    chunks: Iterable[TextChunk],
    *,
    top_k: int = 5,
) -> list[tuple[TextChunk, float]]:
    """Rank chunks using BM25; this is retrieval ranking, not answer confidence."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    query_terms = tokenize(question)
    chunk_list = list(chunks)
    if not query_terms or not chunk_list:
        return []

    tokenized = [tokenize(chunk.text) for chunk in chunk_list]
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    average_length = sum(len(tokens) for tokens in tokenized) / len(tokenized)
    k1 = 1.5
    b = 0.75
    scored: list[tuple[TextChunk, float]] = []

    for chunk, tokens in zip(chunk_list, tokenized):
        frequencies = Counter(tokens)
        length = len(tokens)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            df = document_frequency[term]
            inverse_frequency = math.log(
                1 + (len(chunk_list) - df + 0.5) / (df + 0.5)
            )
            denominator = frequency + k1 * (
                1 - b + b * length / max(average_length, 1)
            )
            score += (
                inverse_frequency * frequency * (k1 + 1) / denominator
            )
        if score > 0:
            scored.append((chunk, score))

    return sorted(
        scored,
        key=lambda item: (-item[1], item[0].page_number, item[0].start_word),
    )[:top_k]
