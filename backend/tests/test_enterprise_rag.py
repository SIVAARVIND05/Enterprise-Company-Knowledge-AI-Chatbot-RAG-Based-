"""Comprehensive automated tests for NovaTech Knowledge AI Assistant."""

from pathlib import Path
from unittest.mock import patch

import pymupdf
from docx import Document as DocxDocument

from app.core.config import get_settings
from app.rag.ingestion import clean_text, extract_document_pages, validate_upload
from app.rag.pipeline import UNAVAILABLE_MESSAGE, get_rag_pipeline


def _auth_headers(client, email: str, password: str) -> dict:
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    token = res.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_user_authentication_and_rbacs(test_env):
    client = test_env

    # Register new employee
    reg = client.post(
        "/api/auth/register",
        json={
            "name": "Rohan Kapoor",
            "email": "rohan@novatech.com",
            "password": "StrongPassword!2026",
        },
    )
    assert reg.status_code == 201, reg.text
    reg_data = reg.json()
    assert reg_data["user"]["role"] == "employee"
    emp_headers = {"Authorization": f"Bearer {reg_data['access_token']}"}

    # Duplicate email blocked
    dup = client.post(
        "/api/auth/register",
        json={
            "name": "Rohan Dup",
            "email": "rohan@novatech.com",
            "password": "StrongPassword!2026",
        },
    )
    assert dup.status_code == 409

    # /me check
    me = client.get("/api/auth/me", headers=emp_headers)
    assert me.status_code == 200
    assert me.json()["email"] == "rohan@novatech.com"

    # Admin-only endpoint rejected for employee
    admin_denied = client.get("/api/admin/users", headers=emp_headers)
    assert admin_denied.status_code == 403

    # Admin login & role update
    admin_headers = _auth_headers(
        client, "admin@novatech.com", "Admin@NovaTech2026!"
    )
    users_res = client.get("/api/admin/users", headers=admin_headers)
    assert users_res.status_code == 200
    assert len(users_res.json()) >= 3

    rohan_id = reg_data["user"]["user_id"]
    promote = client.patch(
        f"/api/admin/users/{rohan_id}/role",
        json={"role": "admin"},
        headers=admin_headers,
    )
    assert promote.status_code == 200
    assert promote.json()["role"] == "admin"

    # Audit log recorded role change
    logs = client.get("/api/admin/audit-logs", headers=admin_headers)
    assert logs.status_code == 200
    assert any(l["action"] == "USER_ROLE_UPDATED" for l in logs.json())


def test_document_extraction_chunking_and_validation(tmp_path: Path):
    # API/Upload validation
    assert validate_upload("policy.pdf", 1024, 10 * 1024 * 1024) == "pdf"
    assert validate_upload("notes.docx", 2048, 10 * 1024 * 1024) == "docx"
    assert validate_upload("readme.txt", 512, 10 * 1024 * 1024) == "txt"

    try:
        validate_upload("malware.exe", 500, 10 * 1024 * 1024)
        assert False, "Expected ValueError for unsupported file type"
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)

    # Clean text normalization
    assert clean_text("Hello   world\r\n\r\n\r\n\r\nLine 2\x00") == "Hello world\n\nLine 2"

    # Multi-page PDF extraction
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(pymupdf.Point(50, 70), "Page one travel reimbursement guidelines.")
    p2 = doc.new_page()
    p2.insert_text(pymupdf.Point(50, 70), "Page two meal allowance is 500 INR per day.")
    doc.save(str(pdf_path))
    doc.close()

    pdf_pages = extract_document_pages(pdf_path, "pdf")
    assert len(pdf_pages) == 2
    assert pdf_pages[0].page_number == 1
    assert "travel reimbursement" in pdf_pages[0].text
    assert pdf_pages[1].page_number == 2

    # DOCX extraction
    docx_path = tmp_path / "sample.docx"
    docx = DocxDocument()
    docx.add_paragraph("NovaTech Finance Expense Guideline for Travel.")
    docx.save(str(docx_path))
    docx_pages = extract_document_pages(docx_path, "docx")
    assert len(docx_pages) == 1
    assert "Finance Expense Guideline" in docx_pages[0].text

    # TXT extraction
    txt_path = tmp_path / "sample.txt"
    txt_path.write_text("First section\fSecond section", encoding="utf-8")
    txt_pages = extract_document_pages(txt_path, "txt")
    assert len(txt_pages) == 2

    # OCR fallback test on a blank-text (image-only) PDF page
    scanned_pdf = tmp_path / "scanned.pdf"
    sdoc = pymupdf.open()
    sp = sdoc.new_page()
    sp.draw_rect(pymupdf.Rect(20, 20, 100, 100), color=(0, 0, 0))
    sdoc.save(str(scanned_pdf))
    sdoc.close()

    with patch("app.rag.ingestion._ocr_pdf_page", return_value="Scanned OCR Policy Text"):
        ocr_pages = extract_document_pages(scanned_pdf, "pdf")
        assert len(ocr_pages) == 1
        assert "Scanned OCR Policy Text" in ocr_pages[0].text


def test_chunking_embedding_chroma_and_deletion(test_env):
    client = test_env
    admin_headers = _auth_headers(
        client, "admin@novatech.com", "Admin@NovaTech2026!"
    )

    # Upload TXT document
    payload = (
        "NovaTech Equipment Stipend Policy:\n"
        "All full-time engineers receive a one-time home-office ergonomic desk stipend "
        "of 25,000 INR upon completing probation."
    ).encode("utf-8")
    up = client.post(
        "/api/documents/upload",
        files={"file": ("Ergonomic_Stipend_Policy.txt", payload, "text/plain")},
        data={"access_level": "employee"},
        headers=admin_headers,
    )
    assert up.status_code == 201, up.text
    doc_data = up.json()
    doc_id = doc_data["document_id"]
    assert doc_data["processing_status"] == "indexed"
    assert doc_data["chunk_count"] >= 1

    # Duplicate content rejected (409)
    dup = client.post(
        "/api/documents/upload",
        files={"file": ("Ergonomic_Stipend_Copy.txt", payload, "text/plain")},
        data={"access_level": "employee"},
        headers=admin_headers,
    )
    assert dup.status_code == 409

    # Verify ChromaDB contains vectors and retrieval finds it
    pipeline = get_rag_pipeline(get_settings())
    hits = pipeline.retrieve(
        question="What is the home-office ergonomic desk stipend?",
        user_id="test-user",
        user_role="employee",
    )
    assert any(h.document_id == doc_id for h in hits)

    # Re-index works
    reindex = client.post(f"/api/documents/{doc_id}/reindex", headers=admin_headers)
    assert reindex.status_code == 200
    assert reindex.json()["processing_status"] == "indexed"

    # Delete removes from DB and ChromaDB
    deleted = client.delete(f"/api/documents/{doc_id}", headers=admin_headers)
    assert deleted.status_code == 200

    get_deleted = client.get(f"/api/documents/{doc_id}", headers=admin_headers)
    assert get_deleted.status_code == 404

    hits_after = pipeline.retrieve(
        question="What is the home-office ergonomic desk stipend?",
        user_id="test-user",
        user_role="employee",
    )
    assert not any(h.document_id == doc_id for h in hits_after)


def test_access_control_private_and_admin_documents(test_env):
    client = test_env
    admin_headers = _auth_headers(
        client, "admin@novatech.com", "Admin@NovaTech2026!"
    )
    emp1_headers = _auth_headers(
        client, "employee@novatech.com", "Employee@NovaTech2026!"
    )

    # Register a second employee
    reg2 = client.post(
        "/api/auth/register",
        json={
            "name": "Second Employee",
            "email": "emp2@novatech.com",
            "password": "StrongPassword!2026",
        },
    )
    assert reg2.status_code == 201
    emp2_headers = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

    # Employee 1 uploads a PRIVATE document containing unique secret codename
    priv_content = (
        "Project Falcon Phoenix Secret Note:\n"
        "The private migration deadline for Employee One is October 29, 2026."
    ).encode("utf-8")
    priv_up = client.post(
        "/api/documents/upload",
        files={"file": ("My_Private_Notes.txt", priv_content, "text/plain")},
        data={"access_level": "private"},
        headers=emp1_headers,
    )
    assert priv_up.status_code == 201
    priv_doc_id = priv_up.json()["document_id"]

    # Admin uploads an ADMIN-ONLY document
    admin_content = (
        "Executive Compensation Board Memo:\n"
        "The confidential Q4 executive acquisition code is NOVA-OMEGA-99."
    ).encode("utf-8")
    adm_up = client.post(
        "/api/documents/upload",
        files={"file": ("Executive_Board_Memo.txt", admin_content, "text/plain")},
        data={"access_level": "admin"},
        headers=admin_headers,
    )
    assert adm_up.status_code == 201

    # Employee 1 CAN query their own private doc
    q_emp1 = client.post(
        "/api/chat",
        json={"question": "What is the private migration deadline for Project Falcon Phoenix?"},
        headers=emp1_headers,
    )
    assert q_emp1.status_code == 200
    assert "October 29, 2026" in q_emp1.json()["assistant_message"]["message_text"]

    # Employee 2 CANNOT retrieve Employee 1's private doc (via API or Chat)
    assert client.get(f"/api/documents/{priv_doc_id}", headers=emp2_headers).status_code == 403
    q_emp2 = client.post(
        "/api/chat",
        json={"question": "What is the private migration deadline for Project Falcon Phoenix?"},
        headers=emp2_headers,
    )
    assert q_emp2.status_code == 200
    assert UNAVAILABLE_MESSAGE in q_emp2.json()["assistant_message"]["message_text"]

    # Even Admin CANNOT retrieve Employee 1's private doc
    q_adm_priv = client.post(
        "/api/chat",
        json={"question": "What is the private migration deadline for Project Falcon Phoenix?"},
        headers=admin_headers,
    )
    assert UNAVAILABLE_MESSAGE in q_adm_priv.json()["assistant_message"]["message_text"]

    # Employee CANNOT retrieve Admin-only document
    q_emp_adm = client.post(
        "/api/chat",
        json={"question": "What is the executive acquisition code NOVA-OMEGA-99?"},
        headers=emp1_headers,
    )
    assert UNAVAILABLE_MESSAGE in q_emp_adm.json()["assistant_message"]["message_text"]

    # Admin CAN retrieve Admin-only document
    q_adm_own = client.post(
        "/api/chat",
        json={"question": "What is the executive acquisition code?"},
        headers=admin_headers,
    )
    assert "NOVA-OMEGA-99" in q_adm_own.json()["assistant_message"]["message_text"]


def test_required_six_rag_benchmark_questions_and_citations(test_env):
    client = test_env
    emp_headers = _auth_headers(
        client, "employee@novatech.com", "Employee@NovaTech2026!"
    )

    # Confirm 8 sample documents were seeded
    docs = client.get("/api/documents", headers=emp_headers)
    assert docs.status_code == 200
    assert len(docs.json()) == 8

    # 1. Casual leave policy
    r1 = client.post(
        "/api/chat",
        json={"question": "What is the casual leave policy?"},
        headers=emp_headers,
    )
    assert r1.status_code == 200
    b1 = r1.json()["assistant_message"]
    assert "12 days" in b1["message_text"]
    assert any(c["filename"] == "HR Leave Policy.pdf" and c["page_number"] in (2, 4) for c in b1["citations"])

    # 2. Work-from-home policy
    r2 = client.post(
        "/api/chat",
        json={"question": "What is the company's work-from-home policy?"},
        headers=emp_headers,
    )
    assert r2.status_code == 200
    b2 = r2.json()["assistant_message"]
    assert "2 days per week" in b2["message_text"]
    assert any(c["filename"] == "Work From Home Policy.pdf" for c in b2["citations"])

    # 3. Attendance requirements
    r3 = client.post(
        "/api/chat",
        json={"question": "What are the attendance requirements?"},
        headers=emp_headers,
    )
    assert r3.status_code == 200
    b3 = r3.json()["assistant_message"]
    assert any(
        term in b3["message_text"]
        for term in ("9:30 AM", "40-hour", "HRMS Attendance", "grace period", "48 hours")
    )
    assert any(c["filename"] == "Employee Attendance Policy.pdf" for c in b3["citations"])

    # 4. Onboarding documents
    r4 = client.post(
        "/api/chat",
        json={"question": "What documents are required for onboarding?"},
        headers=emp_headers,
    )
    assert r4.status_code == 200
    b4 = r4.json()["assistant_message"]
    assert "Photo ID" in b4["message_text"] or "NDA" in b4["message_text"]
    assert any(c["filename"] == "Employee Onboarding Handbook.pdf" and c["page_number"] == 2 for c in b4["citations"])

    # 5. IT security rules
    r5 = client.post(
        "/api/chat",
        json={"question": "What are the company's IT security rules?"},
        headers=emp_headers,
    )
    assert r5.status_code == 200
    b5 = r5.json()["assistant_message"]
    assert any(
        term in b5["message_text"]
        for term in ("MFA", "VPN", "14 characters", "1Password")
    )
    assert any(c["filename"] == "IT Security Guidelines.pdf" for c in b5["citations"])

    # 6. Unanswerable personal salary question
    r6 = client.post(
        "/api/chat",
        json={"question": "What is the salary of an employee named John?"},
        headers=emp_headers,
    )
    assert r6.status_code == 200
    b6 = r6.json()["assistant_message"]
    assert UNAVAILABLE_MESSAGE in b6["message_text"]
    assert b6["citations"] == []

    # Test feedback, analytics, history & deletion
    msg_id = b1["message_id"]
    conv_id = r1.json()["conversation_id"]
    fb = client.post(
        "/api/chat/feedback",
        json={"message_id": msg_id, "rating": 1, "comments": "Accurate citation"},
        headers=emp_headers,
    )
    assert fb.status_code == 200
    assert fb.json()["rating"] == 1

    dash = client.get("/api/analytics/dashboard", headers=emp_headers)
    assert dash.status_code == 200
    assert dash.json()["total_questions"] >= 6

    hist = client.get("/api/chat/history", headers=emp_headers)
    assert hist.status_code == 200
    assert len(hist.json()) >= 1

    del_conv = client.delete(f"/api/chat/history/{conv_id}", headers=emp_headers)
    assert del_conv.status_code == 200


def test_api_validation_errors(test_env):
    client = test_env
    emp_headers = _auth_headers(
        client, "employee@novatech.com", "Employee@NovaTech2026!"
    )

    # Empty question fails pydantic validation (422)
    bad_chat = client.post("/api/chat", json={"question": ""}, headers=emp_headers)
    assert bad_chat.status_code == 422

    # Invalid file upload extension returns 400
    bad_file = client.post(
        "/api/documents/upload",
        files={"file": ("script.py", b"print('hi')", "text/plain")},
        data={"access_level": "private"},
        headers=emp_headers,
    )
    assert bad_file.status_code == 400


def test_streaming_chat_and_health_endpoint(test_env):
    client = test_env
    health = client.get("/api/health")
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["status"] == "healthy"
    assert h_data["ai_mode"] == "demo"

    emp_headers = _auth_headers(
        client, "employee@novatech.com", "Employee@NovaTech2026!"
    )
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"question": "What is the casual leave policy?"},
        headers=emp_headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
        assert '"type": "meta"' in body
        assert '"type": "token"' in body
        assert '"type": "done"' in body
        assert "HR Leave Policy.pdf" in body

