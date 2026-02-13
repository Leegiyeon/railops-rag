import os
import tempfile
import logging
import threading

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.config import settings
from app.schemas import AskData, AskRequest, AskResponse, IngestRequest, IngestResponse
from app.services.embedding import EmbeddingService
from app.services.llm import LlamaCppClient
from app.services.milvus_store import MilvusStore
from app.services.pdf_parser import build_default_parser

app = FastAPI(title=settings.app_name)
logger = logging.getLogger("rag.ingest")

embedding_service = None
milvus_store = None
pdf_parser = None
llm_client = None
init_lock = threading.Lock()
PDF_MAGIC = b"%PDF-"


@app.get("/health")
def health_check():
    ready = all([embedding_service, milvus_store, pdf_parser, llm_client])
    return {"status": "ok", "ready": bool(ready)}


def _ensure_services():
    global embedding_service, milvus_store, pdf_parser, llm_client
    if all([embedding_service, milvus_store, pdf_parser, llm_client]):
        return

    with init_lock:
        if all([embedding_service, milvus_store, pdf_parser, llm_client]):
            return
        logger.info("service_init_start")
        embedding_service = EmbeddingService()
        milvus_store = MilvusStore(vector_dim=embedding_service.dimension)
        pdf_parser = build_default_parser()
        llm_client = LlamaCppClient()
        logger.info("service_init_done")


def _validate_pdf_file(path: str) -> None:
    if not os.path.exists(path):
        raise HTTPException(status_code=400, detail=f"파일이 존재하지 않습니다: '{path}'")
    if not os.path.isfile(path):
        raise HTTPException(status_code=400, detail=f"파일 경로가 아닙니다: '{path}'")
    if os.path.getsize(path) < len(PDF_MAGIC):
        raise HTTPException(status_code=400, detail=f"PDF 파일이 비어 있거나 손상되었습니다: '{path}'")

    with open(path, "rb") as file_obj:
        header = file_obj.read(len(PDF_MAGIC))
    if header != PDF_MAGIC:
        raise HTTPException(
            status_code=400,
            detail=f"유효한 PDF 파일이 아닙니다. 파일 시작 바이트가 '%PDF-'가 아닙니다: '{path}'",
        )


def _validate_pdf_bytes(content: bytes) -> None:
    if len(content) < len(PDF_MAGIC):
        raise HTTPException(status_code=400, detail="업로드 파일이 비어 있거나 손상되었습니다.")
    if content[: len(PDF_MAGIC)] != PDF_MAGIC:
        raise HTTPException(status_code=400, detail="업로드 파일이 유효한 PDF 형식이 아닙니다. (%PDF- 시그니처 누락)")


def _ingest_chunks(chunks, doc_id: str) -> int:
    total = len(chunks)
    batch_size = max(1, settings.ingest_batch_size)
    inserted_total = 0

    logger.info("ingest_start doc_id=%s total_chunks=%d batch_size=%d", doc_id, total, batch_size)
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch_chunks = chunks[start:end]
        vectors = embedding_service.embed_documents([chunk.text for chunk in batch_chunks])
        inserted_total += milvus_store.insert_chunks(batch_chunks, vectors)
        logger.info(
            "ingest_progress doc_id=%s embedded=%d/%d inserted=%d",
            doc_id,
            end,
            total,
            inserted_total,
        )

    logger.info("ingest_done doc_id=%s inserted_chunks=%d", doc_id, inserted_total)
    return inserted_total


@app.post("/ingest", response_model=IngestResponse)
def ingest_pdf(request: IngestRequest):
    _ensure_services()
    _validate_pdf_file(request.pdf_path)
    try:
        chunks = pdf_parser.parse(pdf_path=request.pdf_path, doc_id=request.doc_id)
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"PDF 파싱 실패: '{request.pdf_path}' 파일이 유효한 PDF인지 확인하세요. ({exc})",
        ) from exc
    if not chunks:
        raise HTTPException(status_code=400, detail="PDF에서 추출된 텍스트가 없습니다.")

    inserted = _ingest_chunks(chunks, request.doc_id)
    return IngestResponse(status="success", inserted_chunks=inserted)


@app.post("/ingest/upload", response_model=IngestResponse)
async def ingest_pdf_upload(doc_id: str, file: UploadFile = File(...)):
    _ensure_services()
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일만 업로드 가능합니다.")

    content = await file.read()
    _validate_pdf_bytes(content)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name
        tmp.write(content)

    try:
        try:
            chunks = pdf_parser.parse(pdf_path=tmp_path, doc_id=doc_id)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"PDF 파싱 실패: 업로드 파일이 유효한 PDF인지 확인하세요. ({exc})",
            ) from exc
        if not chunks:
            raise HTTPException(status_code=400, detail="PDF에서 추출된 텍스트가 없습니다.")
        inserted = _ingest_chunks(chunks, doc_id)
        return IngestResponse(status="success", inserted_chunks=inserted)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _read_hit_field(hit, key: str):
    entity = getattr(hit, "entity", None)
    if entity is not None:
        value = entity.get(key)
        if value is not None:
            return value
    if hasattr(hit, "get"):
        return hit.get(key)
    return None


@app.post("/ask", response_model=AskResponse)
def ask_rag(request: AskRequest):
    _ensure_services()
    query_vec = embedding_service.embed_query(request.ask)
    hits = milvus_store.search(query_vec, top_k=settings.top_k)
    if not hits:
        raise HTTPException(status_code=404, detail="검색 결과가 없습니다.")

    best = hits[0]
    contexts = []
    for hit in hits:
        value = _read_hit_field(hit, "text")
        if value:
            contexts.append(value)
    answer = llm_client.answer(request.ask, contexts)

    keywords_raw = _read_hit_field(best, "keywords") or ""
    keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
    page = _read_hit_field(best, "page") or 0

    return AskResponse(
        status="success",
        data=AskData(
            answer=answer,
            keyword=keywords[:3] if keywords else ["RAG", "문서", "검색"],
            page=int(page),
            similarity=float(best.score),
        ),
    )
