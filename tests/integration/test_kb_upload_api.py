"""Knowledge-base upload API: JSON text (backward compatible), PDF / DOCX / TXT files, idempotent
updates, validation errors, and original + extracted text archived in Blob Storage (Azurite).

The search index and embedding deployment are in-memory fakes (no Azure); extraction, chunking,
hashing, incremental update logic and the HTTP layer are the production code.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.api.routes import admin
from app.core.lifecycle import Container
from app.retrieval.indexing import KnowledgeIndexer
from tests.conftest import make_settings
from tests.integration.conftest import AZURITE_CONNECTION_STRING, _port_open
from tests.unit.test_document_extraction import make_docx, make_pdf
from tests.unit.test_rag_grounding import FakeSearch
from tests.unit.test_tools_and_retrieval import embedding_service

pytestmark = pytest.mark.integration
H = {"X-Admin-Key": "admin"}


def _client(with_blob: bool = False, max_upload_mb: int = 20, indexer: bool = True) -> Any:
    settings = make_settings()
    settings.security.admin_api_key = SecretStr("admin")
    settings.search.max_upload_mb = max_upload_mb
    search = FakeSearch()
    svc, api = embedding_service()
    holder: dict[str, Any] = {"search": search, "api": api}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        container = Container(settings=settings)
        container.indexer = KnowledgeIndexer(search, svc, 1200, 150) if indexer else None
        container.missing = {"embeddings": [] if indexer else ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"], "search": []}
        if with_blob:
            from app.core.config import BlobSettings
            from app.storage.blob_client import BlobStore
            from app.storage.storage_service import CallArtifactStorage

            store = BlobStore(
                BlobSettings(
                    connection_string=SecretStr(AZURITE_CONNECTION_STRING), container_knowledge="kb-upload-test"
                )
            )
            await store.ensure_container("kb-upload-test")
            container.blob, container.artifacts = store, CallArtifactStorage(store)
            holder["blob"] = store
        app.state.container = container
        yield
        if with_blob:
            for name in await store.list_names("kb-upload-test", ""):
                await store._service.get_blob_client("kb-upload-test", name).delete_blob()
            await store.close()

    app = FastAPI(lifespan=lifespan)
    app.include_router(admin.router)
    return TestClient(app), holder


def _file(name: str, data: bytes, ctype: str, **form: str) -> dict[str, Any]:
    return {"files": {"file": (name, data, ctype)}, "data": {"document_id": "doc-1", "language": "en", **form}}


def test_json_text_upload_is_backward_compatible() -> None:
    client, holder = _client()
    with client:
        body = {
            "document_id": "refund-policy",
            "title": "Refunds",
            "text": "Refunds take 5 days.\n\nCard: 7 days.",
            "language": "en",
        }
        r = client.post("/admin/kb/documents", json=body, headers=H)
        assert r.status_code == 200
        res = r.json()
        assert {"document_id", "chunks", "embedded", "unchanged", "deleted"} <= set(res) and res["embedded"] == 1
        assert client.post("/admin/kb/documents", json=body, headers=H).json()["embedded"] == 0
        assert client.post("/admin/kb/documents", json={**body, "text": " "}, headers=H).status_code == 422


def test_pdf_upload_index_update_and_idempotency() -> None:
    client, holder = _client()
    with client:
        pdf = make_pdf(3)
        r = client.post("/admin/kb/files", headers=H, **_file("policy.pdf", pdf, "application/pdf", version="1.0"))
        assert r.status_code == 200, r.text
        first = r.json()
        assert first["format"] == "pdf" and first["pages"] == 3 and first["headings"] == 6
        assert first["embedded"] == first["chunks"] and first["sections"] >= 3
        docs = holder["search"].docs.values()
        assert {"POL-TST-001", "POL-TST-002", "POL-TST-003"} <= {p for d in docs for p in d["policy_ids"]}
        assert all(d["version"] == "1.0" and d["source"] == "policy.pdf" for d in docs)
        again = client.post("/admin/kb/files", headers=H, **_file("policy.pdf", pdf, "application/pdf")).json()
        assert again["embedded"] == 0 and again["unchanged"] == first["chunks"]
        shorter = client.post("/admin/kb/files", headers=H, **_file("policy.pdf", make_pdf(1), "application/pdf"))
        assert shorter.json()["deleted"] == first["chunks"] - shorter.json()["chunks"] > 0


def test_docx_and_txt_uploads_use_the_same_pipeline() -> None:
    client, holder = _client()
    with client:
        r = client.post(
            "/admin/kb/files",
            headers=H,
            **_file(
                "returns.docx", make_docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            ),
        )
        assert r.status_code == 200 and r.json()["format"] == "docx"
        assert any("POL-RET-002" in d["section"] for d in holder["search"].docs.values())
        txt = "# سياسة الإلغاء\n\nالإلغاء مجاني قبل الشحن، والمبلغ بيرجع كامل خلال 7 أيام عمل.".encode()
        r = client.post(
            "/admin/kb/files", headers=H, **_file("cancel.txt", txt, "text/plain", document_id="doc-ar", language="ar")
        )
        assert r.status_code == 200 and r.json()["format"] == "txt"
        ar = [d for d in holder["search"].docs.values() if d["document_id"] == "doc-ar"]
        assert ar and ar[0]["language"] == "ar" and ar[0]["title"] == "cancel"  # title falls back to file name


@pytest.mark.parametrize(
    ("name", "data", "ctype", "status", "code"),
    [
        ("empty.pdf", b"", "application/pdf", 400, "empty_file"),
        ("image.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "image/png", 415, "unsupported_type"),
        ("broken.pdf", b"%PDF-1.7 garbage garbage", "application/pdf", 422, "corrupted"),
    ],
)
def test_invalid_uploads(name: str, data: bytes, ctype: str, status: int, code: str) -> None:
    client, holder = _client()
    with client:
        r = client.post("/admin/kb/files", headers=H, **_file(name, data, ctype))
        assert r.status_code == status and r.json()["detail"]["error"] == code
        assert not holder["search"].docs  # nothing indexed


def test_encrypted_too_large_auth_bad_id_and_unavailable_indexer() -> None:
    client, _ = _client(max_upload_mb=1)
    with client:
        r = client.post("/admin/kb/files", headers=H, **_file("s.pdf", make_pdf(1, encrypt="pw"), "application/pdf"))
        assert r.status_code == 422 and r.json()["detail"]["error"] == "encrypted"
        big = b"a" * (1024 * 1024 + 10)
        assert client.post("/admin/kb/files", headers=H, **_file("big.txt", big, "text/plain")).status_code == 413
        assert client.post("/admin/kb/files", **_file("a.txt", b"x" * 100, "text/plain")).status_code == 401
        bad = _file("a.txt", b"hello world " * 10, "text/plain", document_id="../etc/passwd")
        assert client.post("/admin/kb/files", headers=H, **bad).status_code == 422
    client, _ = _client(indexer=False)
    with client:
        r = client.post("/admin/kb/files", headers=H, **_file("a.txt", b"hello world " * 10, "text/plain"))
        assert r.status_code == 503 and r.json()["detail"]["error"] == "knowledge indexing unavailable"


def test_original_and_extracted_text_are_archived_in_blob() -> None:
    if not _port_open(10000):
        pytest.skip("Azurite not running on localhost:10000 (docker compose up -d azurite)")
    client, holder = _client(with_blob=True)
    with client:
        r = client.post("/admin/kb/files", headers=H, **_file("policy.pdf", make_pdf(2), "application/pdf"))
        assert r.status_code == 200, r.text
        source = r.json()["source"]
        assert "kb-upload-test/doc-1/" in source and source.endswith(".pdf")
        names = client.portal.call(holder["blob"].list_names, "kb-upload-test", "doc-1/")
        assert any(n.endswith(".pdf") for n in names) and any(n.endswith(".extracted.txt") for n in names)
        extracted = next(n for n in names if n.endswith(".extracted.txt"))
        text = client.portal.call(holder["blob"].read_bytes, "kb-upload-test", extracted).decode()
        assert "POL-TST-002" in text
        assert all(d["source"] == source for d in holder["search"].docs.values())
