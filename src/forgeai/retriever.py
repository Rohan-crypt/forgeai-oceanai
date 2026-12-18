"""Lightweight local retrieval engine configured dynamically from RetrievalConfig."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from forgeai.doc_loader import DocumentChunk
from forgeai.models import RetrievalConfig


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", text.lower()))


class LocalRetriever:
    """Configurable local retriever supporting keyword, semantic (LSA), and hybrid modes."""

    def __init__(self, chunks: list[DocumentChunk], config: RetrievalConfig) -> None:
        self.chunks = chunks
        self.config = config
        self._texts = [c.text for c in chunks]

        if not self._texts:
            self._word_vec = None
            self._word_mat = None
            self._char_vec = None
            self._char_mat = None
            self._svd = None
            self._dense_mat = None
            return

        self._word_vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._word_mat = self._word_vec.fit_transform(self._texts)

        self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self._char_mat = self._char_vec.fit_transform(self._texts)

        # Dense latent semantic projection when enough chunks/features exist
        n_features = self._word_mat.shape[1]
        n_docs = self._word_mat.shape[0]
        n_comp = min(32, n_docs - 1, n_features - 1)
        if n_comp >= 2:
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            self._dense_mat = self._svd.fit_transform(self._word_mat)
        else:
            self._svd = None
            self._dense_mat = None

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        k = top_k or self.config.top_k
        mode = self.config.retriever_type

        q_word = self._word_vec.transform([query])  # type: ignore[union-attr]
        word_scores = cosine_similarity(q_word, self._word_mat).ravel()

        q_char = self._char_vec.transform([query])  # type: ignore[union-attr]
        char_scores = cosine_similarity(q_char, self._char_mat).ravel()

        if self._svd is not None and self._dense_mat is not None:
            q_dense = self._svd.transform(q_word)
            sem_scores = cosine_similarity(q_dense, self._dense_mat).ravel()
        else:
            sem_scores = char_scores

        # Exact token overlap boost (helps part IDs, codes, numbers)
        q_tokens = _tokenize(query)
        overlap_scores = np.array(
            [
                len(q_tokens & _tokenize(c.text)) / max(len(q_tokens), 1)
                for c in self.chunks
            ],
            dtype=float,
        )

        if mode == "keyword":
            final_scores = 0.75 * word_scores + 0.25 * overlap_scores
        elif mode == "semantic":
            final_scores = 0.65 * sem_scores + 0.35 * char_scores
        else:  # hybrid
            final_scores = 0.45 * word_scores + 0.25 * sem_scores + 0.15 * char_scores + 0.15 * overlap_scores

        top_indices = np.argsort(final_scores)[::-1][:k]
        return [RetrievedChunk(chunk=self.chunks[int(i)], score=float(final_scores[int(i)])) for i in top_indices]
