# NovaTech Knowledge AI — Enterprise RAG Chatbot

A production-style **Retrieval-Augmented Generation (RAG)** Enterprise Knowledge Assistant built for **NovaTech Solutions** using **FastAPI, LangChain, ChromaDB, SQLAlchemy (PostgreSQL / SQLite), React, and Tailwind CSS**.

Employees can upload company policy documents (PDF, DOCX, TXT) and ask natural-language questions across HR, attendance, holidays, IT security, onboarding, and training policies—receiving grounded answers with exact document names and page-number citations, strict anti-hallucination fallbacks, and role-based document access controls.

---

## 1. Project Overview

### Key Capabilities
- **Grounded Enterprise RAG Pipeline:** Extracts, cleans, chunks, embeds, and indexes PDF (with PyMuPDF + `pytesseract` OCR fallback), DOCX, and TXT files into persistent ChromaDB collections.
- **Verifiable Citations & Anti-Hallucination:** Every answer cites source filenames and page numbers. Unanswerable or out-of-scope queries return `"I couldn't find this information in the uploaded company documents."`
- **Role-Based & Document-Level Security:** JWT authentication (`admin` / `employee` roles) plus ChromaDB metadata-enforced ACLs (`public`, `employee`, `admin`, `private`). Private employee documents are never exposed to other users or admins.
- **Prompt Injection Defense:** Retrieved excerpts are isolated inside `<untrusted_document_context>` delimiters and treated strictly as passive reference data.
- **Configurable AI Providers + Transparent Demo Mode:** Supports **OpenAI** (`gpt-4o-mini` / `text-embedding-3-small`) and **Google Gemini** (`gemini-2.5-flash` / `text-embedding-004`). When no external API key is present, automatically runs in clearly labeled **Demo Mode** using local deterministic 512-dim LangChain embeddings and extractive synthesis against real ChromaDB.
- **Enterprise SaaS UI:** Responsive React + Tailwind CSS dashboard with Light/Dark mode, analytics charts, SSE streaming chat, feedback tracking, document search/re-indexing, and an Admin governance console.

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                   React + Tailwind CSS Frontend (Vite)               │
│  Login/Register │ Dashboard Charts │ Streaming RAG Chat │ Docs/Admin │
└─────────────────────────────────┬────────────────────────────────────┘
                                  │ HTTPS / REST + SSE (/api/*)
┌─────────────────────────────────▼────────────────────────────────────┐
│                       FastAPI Backend (Python 3.12+)                 │
│  Auth (JWT+bcrypt) │ RBAC Guards │ Documents API │ Chat/Analytics    │
└──────────┬──────────────────────────────┬────────────────────────────┘
           │                              │
           ▼                              ▼
┌──────────────────────┐       ┌───────────────────────────────────────┐
│ PostgreSQL / SQLite  │       │       LangChain RAG Pipeline          │
│ Users, Documents,    │       │  PyMuPDF/DOCX/OCR -> TextSplitter ->  │
│ Chunks, Chat, Logs,  │       │  OpenAI/Gemini/Demo Embeddings ->     │
│ Feedback             │       │  ChromaDB Persistent Vector Store     │
└──────────────────────┘       └───────────────────────────────────────┘
```

### Repository Structure
```text
.
├── backend/
│   ├── app/
│   │   ├── api/routes/         # auth.py, documents.py, chat.py, analytics.py, admin.py
│   │   ├── core/               # config.py, security.py (JWT & bcrypt)
│   │   ├── db/                 # database.py (SQLAlchemy 2.0 engine & sessions)
│   │   ├── models/             # models.py (7 normalized tables)
│   │   ├── rag/                # ingestion.py, embeddings.py, vector_store.py, pipeline.py
│   │   ├── schemas/            # schemas.py (Pydantic v2 request/response validation)
│   │   ├── services/           # audit_service.py, seed_service.py
│   │   └── main.py             # FastAPI app, CORS, lifespan seeding, /api/health
│   ├── scripts/
│   │   └── generate_sample_docs.py
│   ├── tests/
│   │   ├── conftest.py
│   │   └── test_enterprise_rag.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js       # REST + SSE streaming client
│   │   ├── components/         # Sidebar.jsx, Toast.jsx
│   │   ├── context/            # AuthContext.jsx, ThemeContext.jsx
│   │   ├── pages/              # LoginPage, DashboardPage, ChatPage, DocumentsPage, AdminPage
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── vercel.json
│   └── package.json
├── sample_documents/           # 8 fictional NovaTech demonstration PDFs
├── docs/
│   ├── TESTING_REPORT.md
│   └── INTERVIEW_AND_RESUME.md
├── .env.example
├── docker-compose.yml
├── render.yaml
└── README.md
```

---

## 3. RAG Workflow Explanation

1. **Ingestion & Validation (`app/rag/ingestion.py`):** Validates extensions (`.pdf`, `.docx`, `.txt`) and size limits (`MAX_UPLOAD_SIZE_MB`). Computes SHA-256 hashes to prevent duplicate indexing. Extracts text page-by-page using PyMuPDF (with `pytesseract` OCR fallback for scanned PDF pages), `python-docx`, and UTF-8/latin-1 decoding.
2. **Preprocessing:** Strips null bytes, normalizes line endings/whitespace, and rejects empty/unreadable documents.
3. **Chunking (`app/rag/pipeline.py`):** Splits each page via LangChain `RecursiveCharacterTextSplitter` (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=150`) preserving `document_id`, `filename`, `page_number`, `access_level`, and `uploaded_by`.
4. **Embedding Generation (`app/rag/embeddings.py`):** Generates vector embeddings using OpenAI (`text-embedding-3-small`), Gemini (`models/text-embedding-004`), or `LocalDeterministicEmbeddings` (512-dim normalized vectors in Demo Mode).
5. **Vector Storage (`app/rag/vector_store.py`):** Upserts embeddings with document-title context into persistent ChromaDB collections (`hnsw:space=cosine`) namespaced by provider/model. Supports full deletion and re-indexing.
6. **Access-Controlled Retrieval:** Embeds user query and queries ChromaDB with a strict `where` metadata filter enforcing `access_level` and `uploaded_by`, filtering results below `SIMILARITY_THRESHOLD`.
7. **Grounded Generation & Streaming:** Wraps retrieved excerpts inside `<untrusted_document_context>`, streams tokens via `POST /api/chat/stream` (or synchronous `POST /api/chat`), enforces citations, and emits the strict fallback when evidence is absent.

---

## 4. Database Schema

Normalized SQLAlchemy 2.0 schema compatible with both **PostgreSQL** and **SQLite**:

- `users`: `user_id` (PK), `name`, `email` (unique, indexed), `password_hash`, `role`, `created_at`
- `documents`: `document_id` (PK), `filename`, `file_type`, `file_size`, `file_hash`, `storage_path`, `uploaded_by` (FK -> `users`), `access_level`, `processing_status`, `error_message`, `page_count`, `chunk_count`, `created_at`, `updated_at`
- `document_chunks`: `chunk_id` (PK), `document_id` (FK -> `documents` CASCADE), `page_number`, `chunk_index`, `chunk_text`, `embedding_reference`, `created_at`
- `conversations`: `conversation_id` (PK), `user_id` (FK -> `users` CASCADE), `title`, `created_at`, `updated_at`
- `messages`: `message_id` (PK), `conversation_id` (FK -> `conversations` CASCADE), `role`, `message_text`, `citations_json`, `mode`, `created_at`
- `feedback`: `feedback_id` (PK), `message_id` (FK -> `messages` CASCADE), `user_id` (FK -> `users` CASCADE), `rating`, `comments`, `created_at`
- `audit_logs`: `log_id` (PK), `user_id` (FK -> `users` CASCADE), `action`, `details`, `timestamp`

---

## 5. API Documentation

Interactive OpenAPI/Swagger docs are served at `GET /docs` when running the backend.

| Group | Method & Path | Description | Auth |
|---|---|---|---|
| Health | `GET /api/health` | Service health, DB/AI provider & Demo Mode status | Public |
| Auth | `POST /api/auth/register` | Register employee account (`role=employee`) | Public |
| Auth | `POST /api/auth/login` | Authenticate & obtain JWT bearer token | Public |
| Auth | `GET /api/auth/me` | Current user profile | Bearer |
| Documents | `POST /api/documents/upload` | Upload, extract, chunk & index PDF/DOCX/TXT | Bearer |
| Documents | `GET /api/documents` | List authorized documents (`?search=&status=`) | Bearer |
| Documents | `GET /api/documents/{id}` | Inspect document metadata & sample chunks | Bearer |
| Documents | `DELETE /api/documents/{id}` | Remove document from SQL, disk & ChromaDB | Owner/Admin |
| Documents | `POST /api/documents/{id}/reindex` | Re-extract and re-index document chunks | Owner/Admin |
| Chat | `POST /api/chat` | Synchronous RAG Q&A with citations | Bearer |
| Chat | `POST /api/chat/stream` | SSE token-streaming RAG Q&A | Bearer |
| Chat | `GET /api/chat/history` | List user's conversations | Bearer |
| Chat | `GET /api/chat/history/{id}` | Load conversation messages | Owner |
| Chat | `DELETE /api/chat/history/{id}` | Delete a conversation | Owner |
| Chat | `POST /api/chat/feedback` | Submit thumbs up/down & comment | Owner |
| Analytics | `GET /api/analytics/dashboard` | KPIs, processing breakdown, topic chart, activity | Bearer |
| Analytics | `GET /api/analytics/activity` | Activity feed | Bearer |
| Admin | `GET /api/admin/users` | List all users | Admin |
| Admin | `PATCH /api/admin/users/{id}/role` | Update user role (`admin` / `employee`) | Admin |
| Admin | `GET /api/admin/audit-logs` | View audit trail | Admin |
| Admin | `GET /api/admin/feedback` | Review user feedback | Admin |

---

## 6. Installation & Local Execution Guide

### Prerequisites
- Python 3.11+ (tested on Python 3.13)
- Node.js 20+ and npm
- Optional: `OPENAI_API_KEY` or `GEMINI_API_KEY` (without these, the app runs transparently in Demo Mode)
- Optional: Tesseract OCR installed on PATH for scanned-image PDFs

### Setup & Run Locally

1. **Configure environment:**
   ```bash
   cp .env.example .env
   # Optionally add OPENAI_API_KEY or GEMINI_API_KEY inside .env
   ```

2. **Start Backend (FastAPI):**
   ```bash
   cd backend
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   python scripts/generate_sample_docs.py
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```

3. **Start Frontend (React + Vite):**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

4. **Access the App:**
   - UI: `http://localhost:5173`
   - API Docs: `http://127.0.0.1:8000/docs`
   - Seeded Demo Accounts:
     - **Admin:** `admin@novatech.com` / `Admin@NovaTech2026!`
     - **Employee:** `employee@novatech.com` / `Employee@NovaTech2026!`

---

## 7. Running Automated Tests

```bash
cd backend
pytest -v --tb=short
```
See [docs/TESTING_REPORT.md](docs/TESTING_REPORT.md) for the complete test matrix and benchmark results.

---

## 8. Deployment Guide

### Option A: Docker Compose (Full Stack + PostgreSQL)
```bash
cp .env.example .env
# Set a strong SECRET_KEY, POSTGRES_PASSWORD, and OPENAI_API_KEY or GEMINI_API_KEY
docker compose up --build -d
```
- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000`

### Option B: Production Cloud (Vercel + Render + Managed PostgreSQL)
1. **GitHub Setup:** Push repository (`.gitignore` excludes `.env`, `backend/data/`, `uploads/`, and `chroma_db/`).
2. **Backend + Managed PostgreSQL on Render:**
   - Use the included `render.yaml` Blueprint (mounts a 5 GB persistent disk at `/app/data` for `chroma_db` and uploads, and provisions Managed PostgreSQL).
   - Set `OPENAI_API_KEY` or `GEMINI_API_KEY` and `CORS_ORIGINS=https://your-app.vercel.app` in Render Dashboard.
3. **Frontend on Vercel:**
   - Import the repo in Vercel with Root Directory set to `frontend` (`vercel.json` handles SPA rewrites).
   - Add environment variable `VITE_API_BASE_URL=https://your-render-api.onrender.com`.

---

## 9. Troubleshooting Guide

- **Demo Mode Notice Appears:** Set either `OPENAI_API_KEY` or `GEMINI_API_KEY` in `.env` and restart the backend. Switching embedding providers automatically creates a new ChromaDB collection; use **Re-index** in the Documents page to populate the new provider's collection.
- **CORS Errors in Production:** Ensure `CORS_ORIGINS` on the backend includes your exact Vercel domain (`https://...vercel.app`, no trailing slash).
- **Scanned PDFs Return Empty Text:** Install Tesseract OCR (`tesseract-ocr`) on the host/container so `pytesseract` can extract text from image-only pages.
- **SQLAlchemy / Rollup Native Addon Blocked on Windows App Control:** `requirements.txt` pins SQLAlchemy `2.0.x`, and `frontend/package.json` overrides `rollup` with `@rollup/wasm-node` for clean builds on restricted Windows hosts.

---

## 10. Additional Documentation
- [Testing Report](docs/TESTING_REPORT.md)
- [Resume Description & Interview Q&A](docs/INTERVIEW_AND_RESUME.md)
