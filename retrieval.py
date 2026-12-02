"""
Retrieval over the customs docs: real sentence-transformer embeddings + FAISS when
available (needs network access to download the model the first time), with an
automatic fallback to a local TF-IDF index (scikit-learn, no download needed) so the
whole pipeline still works offline. This mirrors the "always have a working offline
path" approach used in the other two pipelines.
"""
import json
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).parent / "data" / "customs_docs.json"


class _EmbeddingBackend:
    """Tries sentence-transformers + FAISS; falls back to TF-IDF + cosine similarity."""

    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.texts = [f"{d['title']}. {d['text']}" for d in docs]
        self.mode = None
        self._try_embeddings()

    def _try_embeddings(self):
        try:
            from sentence_transformers import SentenceTransformer
            import faiss

            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            vectors = self.model.encode(self.texts, normalize_embeddings=True)
            dim = vectors.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(np.array(vectors).astype("float32"))
            self.mode = "sentence-transformers+faiss"
        except Exception as e:
            print(f"[retrieval] Falling back to TF-IDF (reason: {e!r})")
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer()
            self.matrix = self.vectorizer.fit_transform(self.texts)
            self.mode = "tfidf"

    def search(self, query: str, k: int = 3) -> list[dict]:
        if self.mode == "sentence-transformers+faiss":
            qvec = self.model.encode([query], normalize_embeddings=True).astype("float32")
            scores, idxs = self.index.search(qvec, k)
            return [
                {**self.docs[i], "score": float(scores[0][rank])}
                for rank, i in enumerate(idxs[0]) if i != -1
            ]
        else:
            from sklearn.metrics.pairwise import cosine_similarity

            qvec = self.vectorizer.transform([query])
            sims = cosine_similarity(qvec, self.matrix)[0]
            top_idx = np.argsort(sims)[::-1][:k]
            return [{**self.docs[i], "score": float(sims[i])} for i in top_idx]


_backend = None


def get_backend() -> _EmbeddingBackend:
    global _backend
    if _backend is None:
        docs = json.loads(DATA_FILE.read_text())
        _backend = _EmbeddingBackend(docs)
        print(f"[retrieval] Index built using: {_backend.mode}")
    return _backend


def search_customs_docs(query: str, k: int = 3) -> list[dict]:
    """Access-aware retrieval stub: every result carries its source doc id/title so the
    agent's answer can cite exactly where it came from (the job posting's "source
    references" requirement). A real deployment would also filter by the requesting
    user's permissions here before returning results."""
    return get_backend().search(query, k)


if __name__ == "__main__":
    for r in search_customs_docs("what documents do I need to import restricted goods"):
        print(f"{r['score']:.3f}  {r['title']}")
