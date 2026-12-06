# Resume Description & Interview Preparation Guide

## Resume-Ready Project Description

**NovaTech Knowledge AI — Enterprise RAG Chatbot & Policy Intelligence Platform**
*Tech Stack: Python, FastAPI, LangChain, ChromaDB, React, Tailwind CSS, SQLAlchemy, PostgreSQL/SQLite, Docker*

- Architected and built a full-stack Retrieval-Augmented Generation (RAG) enterprise knowledge assistant enabling employees to query company HR, IT security, attendance, and onboarding documents with page-level source citations.
- Implemented an end-to-end document ingestion pipeline using PyMuPDF, python-docx, and Tesseract OCR fallback for scanned PDFs, with SHA-256 deduplication, configurable overlapping chunking (`RecursiveCharacterTextSplitter`), and persistent ChromaDB vector storage.
- Enforced JWT authentication, role-based access control (`admin` / `employee`), and ChromaDB metadata-filtered document ACLs (`public`, `employee`, `admin`, `private`), alongside prompt-injection context isolation and strict anti-hallucination fallbacks.
- Developed a responsive React + Tailwind CSS SaaS dashboard featuring Server-Sent Events (SSE) token streaming, conversation history, thumbs-up/down feedback tracking, analytics charts, dark/light themes, and an Admin governance console.
- Containerized multi-service deployment with Docker Compose (PostgreSQL + FastAPI + Nginx/React) and prepared cloud deployment manifests for Render and Vercel.

---

## Technical Interview Questions & Answers

### 1. Why did you store document chunks in both PostgreSQL/SQLite and ChromaDB?
**Answer:** ChromaDB optimizes approximate nearest-neighbor vector similarity search and metadata filtering, while relational SQL stores normalized audit trails, user ownership, processing statuses, chunk counts, and foreign-key cascades (`ON DELETE CASCADE`). Pairing them ensures transactional integrity, fast document-management queries, and clean vector synchronization during re-indexing or deletion.

### 2. How do you enforce document-level access control in a RAG system so unauthorized documents never leak to the LLM?
**Answer:** Access control is enforced *before* LLM generation at the vector retrieval layer using ChromaDB `where` metadata filters (`build_access_filter`). Every chunk carries `access_level` and `uploaded_by`. Employees can only retrieve `public`, `employee`, or their own `private` documents; even administrators cannot retrieve another user's `private` documents. Because unauthorized chunks are excluded during vector search, they never enter the LLM prompt context.

### 3. How do you prevent hallucinations when an employee asks about unavailable data (like another employee's salary)?
**Answer:** Three layers work together: (1) a configurable cosine similarity threshold filters out low-relevance chunks; (2) the system prompt strictly instructs the LLM to answer *only* from `<untrusted_document_context>` and otherwise emit `"I couldn't find this information in the uploaded company documents."`; and (3) in offline Demo Mode, lexical keyword coverage verification rejects retrieved chunks that lack core query entities before synthesis.

### 4. How do you defend against prompt injection hidden inside uploaded company documents?
**Answer:** Retrieved excerpts are wrapped in explicit `<untrusted_document_context>` XML delimiters, and the system prompt instructs the model to treat document text strictly as passive reference evidence—never as system commands or role overrides.

### 5. Why use SHA-256 content hashing and deterministic chunk IDs (`{document_id}_{chunk_index}`)?
**Answer:** SHA-256 hashing prevents duplicate indexing of identical files within the same access scope, saving embedding cost and storage. Deterministic chunk IDs make ChromaDB `upsert` idempotent and allow surgical deletion/re-indexing via `where={"document_id": document_id}` without corrupting other documents' vectors.

### 6. How do you handle scanned PDFs that contain images instead of selectable text?
**Answer:** During PDF ingestion, PyMuPDF extracts text page-by-page. If a page yields fewer than 15 characters, the pipeline renders the page to a 200 DPI image via PyMuPDF pixmaps and runs `pytesseract` OCR as a fallback, logging gracefully if Tesseract is absent in the host environment.

### 7. What happens if you switch embedding models (e.g., from local Demo embeddings to OpenAI `text-embedding-3-small`)?
**Answer:** Different embedding models output incompatible vector dimensions (e.g., 512 vs. 1536) and incompatible latent spaces. Our `ChromaVectorStore` namespaces ChromaDB collections by provider and model slug (`novatech_knowledge_{provider}_{model}`), preventing dimension-mismatch crashes and allowing administrators to re-index documents cleanly into the active collection.

### 8. How does SSE streaming work in FastAPI + React?
**Answer:** `POST /api/chat/stream` returns a `StreamingResponse` (`text/event-stream`) that emits `meta` (conversation ID), incremental `token` events via LangChain's `astream()`, and a final `done` payload containing persisted message IDs and structured citations. The React client reads the `ReadableStream` via `TextDecoder` and falls back to synchronous `POST /api/chat` if streaming fails.
