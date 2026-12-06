"""Step 4: Embedding provider abstraction (OpenAI, Gemini, and deterministic local Demo Mode)."""

import hashlib
import math
import re
from typing import List, Tuple

import numpy as np
from langchain_core.embeddings import Embeddings

from app.core.config import Settings

# Lightweight domain synonym groups to improve semantic recall in offline Demo Mode
_SYNONYM_GROUPS = [
    {"leave", "leaves", "pto", "vacation", "timeoff", "absence", "casual", "sick", "annual"},
    {"wfh", "remote", "telecommute", "hybrid", "home"},
    {"attendance", "punctuality", "shift", "timing", "checkin", "clockin", "tardy", "late"},
    {"holiday", "holidays", "festival", "calendar", "observance"},
    {"security", "password", "mfa", "vpn", "phishing", "encryption", "cybersecurity", "laptop"},
    {"onboarding", "joining", "orientation", "induction", "newcomer", "checklist", "documents"},
    {"conduct", "ethics", "harassment", "compliance", "discipline", "behavior"},
    {"training", "learning", "certification", "workshop", "upskilling", "course", "development"},
    {"salary", "compensation", "payroll", "pay", "bonus", "stipend"},
]

_TERM_TO_CONCEPT = {}
for idx, group in enumerate(_SYNONYM_GROUPS):
    for word in group:
        _TERM_TO_CONCEPT[word] = f"__concept_{idx}"


_HASH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "have", "how", "i", "in", "is", "it", "may", "my", "of",
    "on", "or", "our", "that", "the", "their", "this", "to", "what", "when",
    "where", "which", "who", "will", "with", "you", "your",
}


class LocalDeterministicEmbeddings(Embeddings):
    """
    Offline deterministic LangChain-compatible embedding model for Demo Mode.

    Produces 512-dimensional L2-normalized feature-hashed vectors over content words,
    bigrams, domain concept tokens, and character trigrams so ChromaDB similarity
    search works end-to-end without external API keys.
    """

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension

    def _tokenize(self, text: str) -> List[str]:
        raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
        tokens = [t for t in raw_tokens if t not in _HASH_STOPWORDS and len(t) > 1]
        if not tokens:
            tokens = raw_tokens
        features: List[str] = []
        for i, tok in enumerate(tokens):
            features.append(f"w:{tok}")
            if tok in _TERM_TO_CONCEPT:
                features.append(_TERM_TO_CONCEPT[tok])
            if i + 1 < len(tokens):
                features.append(f"bg:{tok}_{tokens[i+1]}")
            if len(tok) >= 5:
                for j in range(len(tok) - 2):
                    features.append(f"c3:{tok[j:j+3]}")
        return features

    def _embed_one(self, text: str) -> List[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        features = self._tokenize(text)
        if not features:
            return vec.tolist()

        counts: dict[str, int] = {}
        for feat in features:
            counts[feat] = counts.get(feat, 0) + 1

        for feat, count in counts.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % self.dimension
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            weight = 1.0 + math.log(count)
            if feat.startswith("w:") or feat.startswith("__concept_"):
                weight *= 4.0
            elif feat.startswith("bg:"):
                weight *= 2.0
            elif feat.startswith("c3:"):
                weight *= 0.4
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_one(text)


def build_embeddings(settings: Settings) -> Tuple[Embeddings, str, str]:
    """
    Instantiate the configured LangChain embedding model.

    Returns:
        (embeddings_instance, provider_name, collection_suffix)
    """
    provider = settings.resolved_embedding_provider
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        model_slug = re.sub(r"[^a-zA-Z0-9]+", "_", settings.OPENAI_EMBEDDING_MODEL).strip("_").lower()
        return (
            OpenAIEmbeddings(
                model=settings.OPENAI_EMBEDDING_MODEL,
                api_key=settings.OPENAI_API_KEY,
            ),
            "openai",
            f"openai_{model_slug}",
        )

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        model_slug = re.sub(r"[^a-zA-Z0-9]+", "_", settings.GEMINI_EMBEDDING_MODEL).strip("_").lower()
        return (
            GoogleGenerativeAIEmbeddings(
                model=settings.GEMINI_EMBEDDING_MODEL,
                google_api_key=settings.GEMINI_API_KEY,
            ),
            "gemini",
            f"gemini_{model_slug}",
        )

    return LocalDeterministicEmbeddings(dimension=512), "demo", "demo_512"
