# Testing Report — NovaTech Knowledge AI Assistant

## 1. Test Environment

- **Backend Runtime:** Python 3.13.14, FastAPI, SQLAlchemy 2.0, ChromaDB (persistent local test directory), LangChain text splitters & embedding abstractions
- **Test Runner:** `pytest 9.2.0` (`backend/tests/test_enterprise_rag.py`)
- **Frontend Build:** Vite 5.4.21 + React 18 + Tailwind CSS (`npm run build` with `@rollup/wasm-node`)
- **AI Execution Mode During Tests:** Local Deterministic Demo Mode (`LLM_PROVIDER=demo`, `EMBEDDING_PROVIDER=demo` — no `OPENAI_API_KEY` or `GEMINI_API_KEY` configured in environment)

## 2. Automated Backend Test Suite Results

Command executed:
```powershell
python -m pytest -v --tb=short
```

Observed result: **7 passed in 23.31s** (100% pass rate).

| Test Function | Coverage Area | Result |
|---|---|---|
| `test_user_authentication_and_rbacs` | Employee registration, duplicate email rejection (`409`), `/api/auth/me`, admin-only route protection (`403`), admin role promotion (`PATCH /api/admin/users/{id}/role`), audit logging | PASSED |
| `test_document_extraction_chunking_and_validation` | Extension/size validation (`.pdf`, `.docx`, `.txt`, rejecting `.exe`), whitespace normalization, multi-page PDF extraction, DOCX extraction, TXT form-feed pagination, OCR fallback hook on blank-text scanned PDF page | PASSED |
| `test_chunking_embedding_chroma_and_deletion` | File upload (`201`), SHA-256 duplicate prevention (`409`), ChromaDB vector indexing & retrieval, document re-indexing, full deletion from SQL + ChromaDB (`404` on re-fetch, zero vector hits post-delete) | PASSED |
| `test_access_control_private_and_admin_documents` | `private` document isolation (owner can query; second employee gets `403` and unavailable chat response; admin also cannot query another employee's `private` document); `admin` document isolation (employee cannot query; admin can query) | PASSED |
| `test_required_six_rag_benchmark_questions_and_citations` | Seeding of 8 sample PDFs, all 6 benchmark questions, citation filename & page verification, feedback submission (`POST /api/chat/feedback`), dashboard analytics, chat history listing & deletion | PASSED |
| `test_api_validation_errors` | Empty chat question (`422`), disallowed file extension upload (`400`) | PASSED |
| `test_streaming_chat_and_health_endpoint` | `GET /api/health` (`status: healthy`, `ai_mode: demo`), `POST /api/chat/stream` SSE events (`meta`, `token`, `done`) | PASSED |

## 3. Six Benchmark Questions Verification

| # | Question | Expected Behavior | Observed Result |
|---|---|---|---|
| 1 | What is the casual leave policy? | Retrieve Casual Leave policy (`12 days`) with `HR Leave Policy.pdf` citation (Page 2 / 4) | **PASSED** — Returned 12 days/year rule & cited `HR Leave Policy.pdf` |
| 2 | What is the company's work-from-home policy? | Retrieve WFH allowance (`2 days per week`) with `Work From Home Policy.pdf` citation | **PASSED** — Returned WFH policy & cited `Work From Home Policy.pdf` |
| 3 | What are the attendance requirements? | Retrieve working hours/grace period/check-in rules with `Employee Attendance Policy.pdf` citation | **PASSED** — Returned attendance policy & cited `Employee Attendance Policy.pdf` |
| 4 | What documents are required for onboarding? | Retrieve mandatory onboarding checklist with `Employee Onboarding Handbook.pdf`, Page 2 citation | **PASSED** — Returned Photo ID / NDA checklist & cited Page 2 |
| 5 | What are the company's IT security rules? | Retrieve password/MFA/VPN/vault rules with `IT Security Guidelines.pdf` citation | **PASSED** — Returned IT security policy & cited `IT Security Guidelines.pdf` |
| 6 | What is the salary of an employee named John? | Return exact unavailability fallback with zero citations | **PASSED** — Returned `"I couldn't find this information in the uploaded company documents."` with `citations: []` |

## 4. Frontend Build Verification

Command executed:
```powershell
npm.cmd run build
```
Observed result: `vite v5.4.21` transformed 2,181 modules and built `dist/index.html`, `dist/assets/index-Bi8AxcRb.css`, and `dist/assets/index-BSKgPaZT.js` cleanly in 11.36s (`exit code 0`).
