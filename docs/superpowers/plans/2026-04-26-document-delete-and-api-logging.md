# Document Delete And API Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add hard delete for documents and make the browser console log every document/chat API call result.

**Architecture:** Keep deletion logic in the documents API so the backend owns cleanup of database rows and stored files. Update the client once with a small fetch wrapper that logs request/response details for every API call, then reuse that wrapper across document upload/status/session/chat calls. Add a delete button in each document list item with a confirmation prompt and refresh the list after deletion.

**Tech Stack:** FastAPI, SQLAlchemy, vanilla JavaScript, pytest, FastAPI TestClient

---

### Task 1: Backend hard delete endpoint

**Files:**
- Modify: `app/api/documents.py`
- Test: `tests/test_documents_api.py`
- Modify: `app/documents/store.py`

- [ ] **Step 1: Write the failing test**

```python
def test_delete_document_removes_rows_and_storage(client):
    upload = client.post(
        "/documents",
        files={"file": ("sample.pdf", minimal_pdf_bytes("delete me"), "application/pdf")},
    )
    document_id = upload.json()["document_id"]

    response = client.delete(f"/documents/{document_id}")

    assert response.status_code == 204
    assert client.get(f"/documents/{document_id}/status").status_code == 404
    assert client.get("/documents").json()["documents"] == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_documents_api.py::test_delete_document_removes_rows_and_storage -v`
Expected: FAIL because `DELETE /documents/{document_id}` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
@router.delete("/{document_id}", status_code=204)
def delete_document(...):
    ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_documents_api.py::test_delete_document_removes_rows_and_storage -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add app/api/documents.py app/documents/store.py tests/test_documents_api.py
git commit -m "feat: hard delete documents"
```

### Task 2: Browser console API logging and UI delete action

**Files:**
- Modify: `app/static/app.js`
- Modify: `app/static/index.html`
- Test: manual browser verification against `http://127.0.0.1:8000/ui`

- [ ] **Step 1: Write the UI behavior change**

```javascript
// Add a wrapper that logs request metadata and parsed responses to the console.
// Add a delete button to each document row that calls DELETE /documents/{id}.
```

- [ ] **Step 2: Run the app and verify the console logs**

Run: open `/ui`, upload a PDF, observe console output for `GET /documents`, `POST /documents`, `GET /documents/{id}/status`, and chat calls.

- [ ] **Step 3: Verify delete flow**

Run: click the delete button on a document, confirm the dialog, and check that the row disappears and the browser console shows the delete response.

- [ ] **Step 4: Commit**

```bash
git add app/static/app.js app/static/index.html
git commit -m "feat: log api calls in ui and add delete action"
```
