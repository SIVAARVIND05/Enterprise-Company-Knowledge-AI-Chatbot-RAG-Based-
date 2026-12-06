"""Step 5 & Step 6: Persistent ChromaDB vector store with RBAC metadata filtering."""

import re
from dataclasses import dataclass
from typing import List

import chromadb
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.models.models import UserRole


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_text: str
    similarity: float
    access_level: str


class ChromaVectorStore:
    """Manages persistent ChromaDB storage, deduplication, deletion, and access-filtered search."""

    def __init__(self, settings: Settings, embeddings: Embeddings, collection_suffix: str) -> None:
        self.settings = settings
        self.embeddings = embeddings
        safe_suffix = re.sub(r"[^a-zA-Z0-9_]", "_", collection_suffix)
        self.collection_name = f"novatech_knowledge_{safe_suffix}"
        self.client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(
        self,
        chunk_ids: List[str],
        texts: List[str],
        metadatas: List[dict],
    ) -> None:
        """Generate embeddings (with document title context) and upsert chunks into ChromaDB."""
        if not chunk_ids:
            return
        contextual_texts = [
            f"{meta.get('filename', '')}\n{text}"
            for text, meta in zip(texts, metadatas)
        ]
        vectors = self.embeddings.embed_documents(contextual_texts)
        self.collection.upsert(
            ids=chunk_ids,
            documents=texts,
            embeddings=vectors,
            metadatas=metadatas,
        )

    def delete_document(self, document_id: str) -> None:
        """Delete all vectors belonging to a document across collections."""
        self.collection.delete(where={"document_id": document_id})

    @staticmethod
    def build_access_filter(user_id: str, user_role: str) -> dict:
        """
        Build a strict ChromaDB metadata filter enforcing document-level access controls.

        - 'public' and 'employee' documents: accessible to all authenticated users.
        - 'admin' documents: accessible only to users with role == 'admin'.
        - 'private' documents: accessible ONLY to the uploading user (even admins cannot
          query another employee's private document).
        """
        allowed_shared = ["public", "employee"]
        if user_role == UserRole.ADMIN.value:
            allowed_shared.append("admin")

        return {
            "$or": [
                {"access_level": {"$in": allowed_shared}},
                {
                    "$and": [
                        {"access_level": "private"},
                        {"uploaded_by": user_id},
                    ]
                },
            ]
        }

    def search(
        self,
        query: str,
        user_id: str,
        user_role: str,
        top_k: int,
        similarity_threshold: float,
    ) -> List[RetrievedChunk]:
        """Search persistent ChromaDB using user permissions and similarity thresholding."""
        total_count = self.collection.count()
        if total_count == 0:
            return []

        query_vector = self.embeddings.embed_query(query)
        where_filter = self.build_access_filter(user_id=user_id, user_role=user_role)

        n_results = min(max(top_k * 2, top_k), total_count)
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        retrieved: List[RetrievedChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance is in [0, 2]; similarity = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            if similarity < similarity_threshold:
                continue
            retrieved.append(
                RetrievedChunk(
                    chunk_id=cid,
                    document_id=str(meta.get("document_id", "")),
                    filename=str(meta.get("filename", "Unknown")),
                    page_number=int(meta.get("page_number", 1)),
                    chunk_text=text,
                    similarity=round(similarity, 4),
                    access_level=str(meta.get("access_level", "employee")),
                )
            )

        retrieved.sort(key=lambda item: item.similarity, reverse=True)
        return retrieved[:top_k]
